# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Catalogue equation kernel replay

"""Compare all committed state and event words at each catalogue input edge."""

from __future__ import annotations

from pathlib import Path

import pytest

from sc_neurocore.compiler.verilog_compiler import compile_to_verilog
from sc_neurocore.neurons.equation_builder import EquationNeuron
from sc_neurocore.neurons.models.brunel_wang import BrunelWangNeuron
from sc_neurocore.neurons.models.lapicque import LapicqueNeuron
from sc_neurocore.neurons.universal_dsl import UniversalNeuron, load_schema
from tests.bit_true_cosim_support import _q_input
from tests.bit_true_drive_support import execute, kernel_words
from tests.engine_requirement import require_engine
from tests.test_cosim_adaptive_threshold_if import _CONFIG, _DRIVES as ADAPTIVE_DRIVES
from tests.test_cosim_brunel_wang import _gates
from tests.test_cosim_resonate_and_fire import (
    _DRIVES as RESONANT_DRIVES,
    _RTL_CONFIG,
    _configured_schema,
)
from tests.test_native_equation_division import _native_rtl

require_engine()


def _compare(
    model: EquationNeuron, inputs: tuple[float, ...], width: int, mode: str, tmp: Path
) -> list[list[int]]:
    """Apply identical encoded inputs to both kernels and both registered RTL paths."""
    fraction = width // 2
    drives = [_q_input(value, width, fraction) for value in inputs]
    expected = kernel_words(model, drives, width, fraction, mode, tmp)
    direct = compile_to_verilog(model, "trial", width, fraction, function_lowering=mode)
    replay = _native_rtl(model, "trial", width, fraction, mode)
    outputs = [f"{name}_out" for name in model.equations]
    ports = ", ".join(f".{port}({port})" for port in outputs)
    fmt = " ".join(["%0d"] * (len(outputs) + 1))
    bench = tmp / "tb.sv"
    bench.write_text(
        f"""module tb;
reg clk = 0, rst_n = 0;
reg signed [{width - 1}:0] drive;
wire spike;
wire signed [{width - 1}:0] {", ".join(outputs)};
trial dut(.clk(clk), .rst_n(rst_n), .I_t(drive), .spike_out(spike), {ports});
always #5 clk = ~clk;
initial begin
    repeat (2) begin
        rst_n = 0;
        repeat (2) @(negedge clk);
        rst_n = 1;
        repeat ({len(drives)}) begin
            if ($fscanf(32'h80000000, "%d", drive) != 1) $fatal(1, "missing input");
            @(posedge clk); #1;
            $display("{fmt}", spike, {", ".join(outputs)});
        end
        @(negedge clk);
    end
    $finish(0);
end
endmodule
""",
        encoding="utf-8",
    )
    stdin = "".join(f"{word}\n" for word in drives) * 2
    for name, source in (("direct", direct), ("replay", replay)):
        rtl, binary = tmp / f"{name}.sv", tmp / name
        rtl.write_text(source, encoding="utf-8")
        execute(["iverilog", "-g2012", "-s", "tb", "-o", str(binary), str(rtl), str(bench)])
        trace = execute(["vvp", str(binary)], stdin)
        words = [list(map(int, row.split())) for row in trace.splitlines()]
        assert words == expected * 2, name
    return expected


@pytest.mark.parametrize("voltage,event", [(5.5, None), (11.0, None), (12.0, 248), (22.0, 69)])
def test_lapicque(voltage: float, event: int | None, tmp_path: Path) -> None:
    """Keep the single threshold event and excitation latch at the reference sample."""
    neuron = UniversalNeuron.from_schema("lapicque").to_equation_neuron()
    rows = _compare(neuron, (voltage,) * 1000, 64, "v2", tmp_path)
    assert [i for i, row in enumerate(rows) if row[0]] == ([] if event is None else [event])
    assert [row[2] for row in rows] == [
        1 << 32 if event is not None and i >= event else 0 for i in range(1000)
    ]


def test_lapicque_reversal_preserves_first_excitation(tmp_path: Path) -> None:
    """A second upward crossing must not rearm the source excitation latch."""
    drives = (22.0,) * 100 + (-22.0,) * 140 + (22.0,) * 180
    neuron = UniversalNeuron.from_schema("lapicque").to_equation_neuron()
    rows = _compare(neuron, drives, 64, "v2", tmp_path)
    source = LapicqueNeuron.lapicque_1907()
    crossings = []
    previous = 0
    for index, (drive, (event, voltage, excited)) in enumerate(zip(drives, rows, strict=True)):
        assert event == source.step(drive)
        assert excited == int(source.excited) << 32
        assert abs(voltage / 2**32 - source.v) < 7.0e-8
        if previous < 1 << 32 <= voltage:
            crossings.append(index)
        previous = voltage
    assert rows[239][1] < 0
    assert crossings == [69, 356]
    assert [i for i, row in enumerate(rows) if row[0]] == [69]


def test_resonate_and_fire(tmp_path: Path) -> None:
    """Compare the complete oscillatory drive before and after threshold crossing."""
    neuron = UniversalNeuron(_configured_schema(_RTL_CONFIG)).to_equation_neuron()
    rows = _compare(neuron, RESONANT_DRIVES, 64, "v2", tmp_path)
    assert [i for i, row in enumerate(rows) if row[0]] == [18]
    # The source trace can represent every fractional bit in binary64.
    assert all(abs(word) < 1 << 53 for row in rows for word in row[1:])


@pytest.mark.parametrize("mode", ["lut-v1", "v2"])
def test_brunel_wang(mode: str, tmp_path: Path) -> None:
    """Observe all seven edges of each step, including latched gates and midpoint state.

    ``v2`` keeps the step of every event. The coarse exponential table of ``lut-v1`` lets
    the magnesium block act too weakly, so its events come up to two steps early.
    """
    neuron = UniversalNeuron.from_schema("brunel_wang").to_equation_neuron()
    drive = tuple(value for i in range(128) for value in (*_gates(i), 0.0, 0.0, 0.0))
    rows = _compare(neuron, drive, 32, mode, tmp_path)
    flag = 1 + list(neuron.equations).index("spike_flag")
    assert {row[flag] for row in rows[6::7]} == {0, 1 << 16}
    assert {row[0] for row in rows} == {0, 1}
    reference = BrunelWangNeuron()
    events = [i for i in range(128) if reference.step(*_gates(i))]
    seen = [i for i, row in enumerate(rows[6::7]) if row[flag] >> 16]
    assert len(seen) == len(events)
    early = 0 if mode == "v2" else 2
    assert all(0 <= event - step <= early for step, event in zip(seen, events, strict=True))


@pytest.mark.parametrize("drive", [ADAPTIVE_DRIVES, (20.0,) * 512], ids=["varying", "train"])
def test_adaptive_threshold(drive: tuple[float, ...], tmp_path: Path) -> None:
    """Check voltage reset and threshold adaptation under varying and constant current."""
    model = UniversalNeuron.from_schema("adaptive_threshold_if", parameter_overrides=_CONFIG)
    rows = _compare(model.to_equation_neuron(), drive, 64, "v2", tmp_path)
    assert {row[0] for row in rows} == {0, 1}
    assert all(v == -65 * (1 << 32) for spike, v, _ in rows if spike)


@pytest.mark.parametrize("mode", ["lut-v1", "v2"])
@pytest.mark.parametrize("current", [-0.5, 0.5])
def test_amari_field(mode: str, current: float, tmp_path: Path) -> None:
    """Check both signs of scalar drive across all four symmetric sites."""
    neuron = UniversalNeuron.from_schema("amari_field").to_equation_neuron()
    rows = _compare(neuron, (current,) * 64, 32, mode, tmp_path)
    assert all(row[0] == 0 and len(set(row[1:])) == 1 for row in rows)
    assert rows[-1][1] * current > 0


@pytest.mark.parametrize("mode", ["lut-v1", "v2"])
def test_amari_ring_with_changing_activity(mode: str, tmp_path: Path) -> None:
    """Distinguish the opposite site from both neighbours as each site crosses zero."""
    schema = load_schema("amari_field")
    initial = (0.25, 0.0, -0.125, -0.0625)
    schema["state"] = {f"u{i}": value for i, value in enumerate(initial)}
    neuron = UniversalNeuron(schema).to_equation_neuron()
    drives = (0.0,) * 8 + (0.5,) * 16 + (-1.0,) * 24 + (0.75,) * 16
    rows = _compare(neuron, drives, 32, mode, tmp_path)

    # Q16.16 coefficients of the periodic kernel in order of increasing offset.
    weights = (49152, 6352, -4778, 6352)
    state = [int(value * 65536) for value in initial]
    for step, current in enumerate(drives):
        active = [word > 0 for word in state]
        for i, word in enumerate(state):
            total = sum(weight for j, weight in enumerate(weights) if active[(i + j) % 4])
            delta = (total >> 1) + int(current * 65536) - word
            # Divide by tau toward zero, then apply dt with an arithmetic shift.
            slope = (abs(delta) // 10) * (-1 if delta < 0 else 1)
            state[i] = word + (slope >> 1)
        assert rows[step] == [0, *state], step
    for site in range(1, 5):
        assert {row[site] > 0 for row in rows} == {False, True}
