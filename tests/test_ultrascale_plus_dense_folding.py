# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the folded dense layer and its plan

"""Hold the plan of a folded dense layer and simulate its circuit clock by clock."""

from __future__ import annotations

import random
import shutil
import subprocess
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tests.neuron_rtl_support import needs_icarus, simulate
from tools.ultrascale_dense_folding import plan_dense_fold
from tools.host_limits import time_limit

_CORE = Path(__file__).parents[1] / "hdl" / "sc_dense_folded_q88_core.v"


def test_dense_fold_plan_fits_zu3eg_shd_scale_contract() -> None:
    """The layer of the manual fits the DSP slices of the ZU3EG in seven clocks."""
    assert plan_dense_fold(n_inputs=64, n_outputs=32, dsp_budget=360).to_dict() == {
        "n_inputs": 64,
        "n_outputs": 32,
        "mac_count": 2048,
        "dsp_budget": 360,
        "output_parallelism": 5,
        "input_parallelism": 64,
        "dsp_per_cycle": 320,
        "input_fold_factor": 1,
        "output_fold_factor": 7,
        "compute_cycles": 7,
        "fold_required": True,
        "fits_dsp_budget": True,
    }


@given(inputs=st.integers(0, 300), outputs=st.integers(0, 300), budget=st.integers(0, 2000))
def test_every_plan_covers_the_layer_within_its_budget(
    inputs: int, outputs: int, budget: int
) -> None:
    """The folds multiply back to at least the layer, and never use more slices than given."""
    plan = plan_dense_fold(inputs, outputs, budget)

    assert plan.mac_count == inputs * outputs
    assert plan.fold_required is (plan.mac_count > budget)
    assert plan.fits_dsp_budget is (plan.mac_count > 0 and budget > 0)
    assert plan.dsp_per_cycle <= budget
    assert plan.compute_cycles * plan.dsp_per_cycle >= plan.mac_count * plan.fits_dsp_budget
    if plan.fits_dsp_budget:
        assert (plan.input_fold_factor - 1) * plan.input_parallelism < inputs
        assert (plan.output_fold_factor - 1) * plan.output_parallelism < outputs


@pytest.mark.parametrize("sizes", [(-1, 32, 360), (64, -1, 360), (64, 32, -1)])
def test_dense_fold_plan_rejects_negative_dimensions(sizes: tuple[int, int, int]) -> None:
    """A negative size or budget is refused."""
    with pytest.raises(ValueError, match="must be non-negative"):
        plan_dense_fold(*sizes)


def test_rust_dense_fold_contracts_pass(
    cargo_lib_test: Callable[[str], subprocess.CompletedProcess[str]],
) -> None:
    """The planner of the engine passes its own cases."""
    completed = cargo_lib_test("dense_fold")
    assert completed.returncode == 0


@dataclass(frozen=True)
class _Shape:
    """Parameters of one instance of the circuit."""

    inputs: int
    neurons: int
    parallel: int
    width: int = 16
    fraction: int = 8
    accumulator: int = 48
    threshold: int = 256


@dataclass(frozen=True)
class _Layer:
    """Input codes, weight codes by neuron and input, and the two settings."""

    inputs: tuple[int, ...]
    weights: tuple[tuple[int, ...], ...]
    gain: int
    leak: int


def _answer(shape: _Shape, layer: _Layer, neuron: int) -> tuple[bool, bool]:
    """Return the spike of a neuron and whether its value leaves the accumulator.

    Python's integers have no width, so nothing is cut off before the comparison.
    """
    products = (x * w >> shape.fraction for x, w in zip(layer.inputs, layer.weights[neuron]))
    scaled = (sum(products) * layer.gain >> shape.fraction) - layer.leak
    highest = (1 << (shape.accumulator - 1)) - 1
    kept = max(min(scaled, highest), -highest - 1)
    return kept >= shape.threshold, kept != scaled


@dataclass
class _Core:
    """The lines of the circuit after a clock, computed with exact integers."""

    shape: _Shape
    spikes: list[bool] = field(default_factory=list)
    overflow: bool = False
    clocks: int = 0

    def run(self, layer: _Layer) -> Iterator[str]:
        """Yield what the bench prints in every clock of one run."""
        self.spikes, self.overflow, self.clocks = [False] * self.shape.neurons, False, 0
        yield self.line(running=True, done=False)
        for first in range(0, self.shape.neurons, self.shape.parallel):
            for neuron in range(first, min(first + self.shape.parallel, self.shape.neurons)):
                self.spikes[neuron], beyond = _answer(self.shape, layer, neuron)
                self.overflow = self.overflow or beyond
            self.clocks += 1
            last = first + self.shape.parallel >= self.shape.neurons
            yield self.line(running=not last, done=last)
        yield self.line(running=False, done=False)

    def line(self, *, running: bool, done: bool) -> str:
        """Return one printed line."""
        spikes = "".join(str(int(spike)) for spike in reversed(self.spikes))
        flags = f"{running:d}{running:d}{done:d}{self.overflow:d}"
        return f"{flags} {spikes} {self.clocks}"


def _word(codes: Sequence[int], width: int) -> str:
    """Return a Verilog literal that holds the codes, the first one lowest."""
    word = sum((code % (1 << width)) << (index * width) for index, code in enumerate(codes))
    return f"{width * len(codes)}'h{word:x}"


def _bench(shape: _Shape, layers: Sequence[_Layer], after: str = "") -> str:
    """Return a bench that prints the lines of the circuit in every clock of the runs."""
    clocks = (shape.neurons + shape.parallel - 1) // shape.parallel
    steps = "\n    ".join(
        f"x = {_word(layer.inputs, shape.width)}; gain = {_word([layer.gain], shape.width)}; "
        f"w = {_word([code for row in layer.weights for code in row], shape.width)}; "
        f"leak = {_word([layer.leak], shape.width)}; start = 1; @(negedge clk); show; "
        # The start stays active in the first clock of the run, where it has no effect.
        f"@(negedge clk); show; start = 0; repeat ({clocks}) begin @(negedge clk); show; end"
        for layer in layers
    )
    return f"""
`timescale 1ns / 1ps
module bench;
  reg clk = 0, rst_n = 1, start = 0;
  reg [{shape.width * shape.inputs - 1}:0] x = 0;
  reg [{shape.width * shape.inputs * shape.neurons - 1}:0] w = 0;
  reg [{shape.width - 1}:0] gain = 0, leak = 0;
  wire [{shape.neurons - 1}:0] spikes;
  wire valid, done, running, overflow;
  wire [31:0] clocks;
  sc_dense_folded_q88_core #(.N_INPUTS({shape.inputs}), .N_NEURONS({shape.neurons}),
    .DATA_WIDTH({shape.width}), .FRAC_BITS({shape.fraction}), .ACC_WIDTH({shape.accumulator}),
    .PARALLEL_NEURONS({shape.parallel}), .THRESHOLD_Q({shape.threshold})) dut (
    .clk(clk), .rst_n(rst_n), .start_pulse(start), .x_input_fp(x), .weight_fp(w),
    .cfg_leak(leak), .cfg_gain(gain), .spikes(spikes), .step_valid(valid), .run_done(done),
    .running(running), .overflow(overflow), .compute_cycle_count(clocks));
  always #1 clk = ~clk;
  task show; $display("%b%b%b%b %b %0d", running, valid, done, overflow, spikes, clocks); endtask
  initial begin
    @(negedge clk); rst_n = 0; #0.1 show; @(negedge clk); rst_n = 1;
    {steps}
    {after}
    $finish(0);
  end
endmodule
"""


def _printed(
    directory: Path, shape: _Shape, layers: Sequence[_Layer], after: str = ""
) -> list[str]:
    """Return the lines of the circuit in every clock of one run for each layer."""
    return simulate(directory, _bench(shape, layers, after), _CORE.read_text(encoding="utf-8"))


def _layers(shape: _Shape, count: int) -> list[_Layer]:
    """Return the four corners of the format and drawn layers."""
    draw = random.Random(20261222)
    high = (1 << (shape.width - 1)) - 1
    corners = [
        _Layer((x,) * shape.inputs, ((w,) * shape.inputs,) * shape.neurons, gain, leak)
        for x, w, gain, leak in (
            (high, high, high, -high - 1),
            (-high - 1, high, high, high),
            (-high - 1, -high - 1, -high - 1, high),
            (0, 0, 0, 0),
        )
    ]

    def codes(number: int) -> tuple[int, ...]:
        """Return codes from the whole format and from a tenth of it."""
        reach = draw.choice([high, high // 10])
        return tuple(draw.randint(-reach - 1, reach) for _ in range(number))

    for _ in range(count):
        gain, leak = codes(2)
        rows = tuple(codes(shape.inputs) for _ in range(shape.neurons))
        corners.append(_Layer(codes(shape.inputs), rows, gain, leak))
    return corners


_SHAPES = {
    "manual": _Shape(4, 3, 2),
    "one-by-one": _Shape(1, 1, 1),
    "wide-group": _Shape(5, 3, 4, threshold=-7),
    "one-at-a-time": _Shape(3, 5, 1, width=12, fraction=4),
    "narrow-accumulator": _Shape(3, 4, 2, accumulator=24),
    "whole-numbers": _Shape(8, 2, 2, width=8, fraction=0, accumulator=16, threshold=100),
}


@needs_icarus
@pytest.mark.parametrize("name", sorted(_SHAPES))
def test_the_folded_core_answers_as_exact_integers_in_every_clock(
    tmp_path: Path, name: str
) -> None:
    """Spikes, clocks and the overflow line agree, and a start within a run has no effect."""
    shape = _SHAPES[name]
    layers = _layers(shape, 60)
    core = _Core(shape, [False] * shape.neurons)
    expected = [core.line(running=False, done=False)]
    for layer in layers:
        expected.extend(core.run(layer))

    assert _printed(tmp_path, shape, layers) == expected
    beyond = {_answer(shape, layer, 0)[1] for layer in layers}
    assert beyond == ({False, True} if shape.accumulator < 48 else {False})


@needs_icarus
@pytest.mark.parametrize(
    ("threshold", "fraction", "leak", "weight", "gain", "line"),
    [
        (32767, 0, -1, 86, 127, "0010 1 1"),
        (32767, 0, -2, 86, 127, "0011 1 1"),
        (-32768, 0, 2, -86, 127, "0010 1 1"),
        (-32768, 0, 3, -86, 127, "0011 1 1"),
        (-32767, 0, 2, -86, 127, "0010 0 1"),
        (-3, 4, 0, -1, 16, "0010 1 1"),
        (-2, 4, 0, -1, 16, "0010 0 1"),
    ],
    ids=["highest", "above", "lowest", "below", "under-threshold", "rounded-down", "not-to-zero"],
)
def test_the_ends_of_the_accumulator_and_the_threshold_are_exact(
    tmp_path: Path, threshold: int, fraction: int, leak: int, weight: int, gain: int, line: str
) -> None:
    """The last value that fits is no overflow, and a product is rounded down before the sum."""
    shape = _Shape(3, 1, 1, width=8, fraction=fraction, accumulator=16, threshold=threshold)
    layer = _Layer((1, 1, 1), ((weight,) * 3,), gain, leak)

    assert _printed(tmp_path, shape, [layer])[2] == line


@needs_icarus
def test_a_reset_within_a_run_clears_every_line(tmp_path: Path) -> None:
    """The reset does not wait for the clock, and the next run starts at the first neuron."""
    shape = _Shape(2, 3, 1, accumulator=20)
    layer = _Layer((30000, 30000), ((30000, 30000),) * 3, 30000, 0)
    core = _Core(shape, [False] * shape.neurons)
    idle = core.line(running=False, done=False)
    run = list(core.run(layer))
    again = (
        "start = 1; @(negedge clk); start = 0; @(negedge clk); show; #0.5 rst_n = 0; #0.1 show; "
    )
    again += "@(negedge clk); rst_n = 1; start = 1; @(negedge clk); show; start = 0; "
    again += "repeat (4) begin @(negedge clk); show; end"

    lines = _printed(tmp_path, shape, [layer], again)

    assert run[-1] == "0001 111 3"
    assert lines == [idle, *run, run[1], idle, *run]


@pytest.mark.skipif(shutil.which("verilator") is None, reason="Verilator runs the circuit")
def test_a_lane_without_a_neuron_adds_nothing_to_the_overflow(tmp_path: Path) -> None:
    """Three neurons in groups of two leave a lane empty, which has no weights to read.

    Verilator is told to read ones beyond the weights, and with them the empty lane would
    overflow. Icarus reads an unknown value, and no comparison with one is true.
    """
    shape = _Shape(2, 3, 2, accumulator=16)
    layer = _Layer((-32768, -32768), ((0, 0),) * 3, 32767, -1)
    core = _Core(shape, [False] * shape.neurons)
    (tmp_path / "bench.v").write_text(_bench(shape, [layer]), encoding="utf-8")
    built = ["verilator", "--binary", "--timing", "--x-assign", "1", "-Wno-fatal"]
    built += ["--top-module", "bench", "bench.v", str(_CORE)]
    subprocess.run(built, cwd=tmp_path, capture_output=True, check=True, timeout=time_limit(180))
    run = subprocess.run(
        [str(tmp_path / "obj_dir" / "Vbench")],
        capture_output=True,
        text=True,
        check=True,
        timeout=time_limit(60),
    )

    printed = [line for line in run.stdout.splitlines() if "$finish" not in line]
    assert printed == [core.line(running=False, done=False), *core.run(layer)]
    assert not core.overflow
