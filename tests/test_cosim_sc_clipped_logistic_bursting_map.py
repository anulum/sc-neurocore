# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — retained clipped-logistic map Python-to-Verilog co-simulation

"""Exact Q8.8 words and bounded Q16.16 trajectories for the retained clipped-logistic fast/slow map."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

from sc_neurocore.compiler.equation_compiler import Q88
from sc_neurocore.neurons.models.sc_clipped_logistic_bursting_map import (
    SCClippedLogisticBurstingMapNeuron,
)
from sc_neurocore.neurons.universal_dsl import UniversalNeuron
from tests.bit_true_drive_support import kernel_words
from tests.cosim_support import HAS_IVERILOG
from tools.host_limits import time_limit

SCHEMA_DIR = Path(__file__).resolve().parents[1] / "src/sc_neurocore/neurons/model_schemas"
TraceRow = tuple[int, float, float]


MODULE = "sc_clipped_logistic_bursting_map"
DEFAULT_MODULE = "sc_scclippedlogisticburstingmapneuron"
RTL = Path(__file__).resolve().parents[1] / "hdl/formal/catalogue" / f"{MODULE}.v"


def _rtl_words(verilog: str, module: str, width: int, drives: list[int]) -> list[list[int]]:
    """Compile the selected top and sample public ports after reset and each commit."""
    assert HAS_IVERILOG, "iverilog is required for retained clipped-logistic co-simulation"
    bench = f"""`timescale 1ns / 1ps
module tb;
reg clk=0, rst_n=0;
reg signed [{width - 1}:0] drive;
reg signed [{width - 1}:0] words [0:{len(drives) - 1}];
wire signed [{width - 1}:0] x,y;
wire event_out;
integer i;
always #5 clk = ~clk;
{module} uut(.clk(clk),.rst_n(rst_n),.I_t(drive),.spike_out(event_out),.x_out(x),.y_out(y));
initial begin
  $readmemh("words.hex",words);
  #11;
  $display("TRACE %0d %0d %0d",event_out,x,y);
  rst_n=1;
  for(i=0;i<{len(drives)};i=i+1) begin
    drive=words[i];
    @(posedge clk); #1;
    if (x !== uut.x_reg || y !== uut.y_reg) $fatal(1, "state and ports differ");
    $display("TRACE %0d %0d %0d",event_out,x,y);
  end
  $finish;
end
endmodule
"""
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        (root / "words.hex").write_text("".join(f"{word % (1 << width):x}\n" for word in drives))
        (root / "dut.v").write_text(verilog, encoding="utf-8")
        (root / "tb.v").write_text(bench)
        subprocess.run(
            ["iverilog", "-g2012", "-s", "tb", "-o", "sim", "dut.v", "tb.v"],
            cwd=root,
            check=True,
            timeout=time_limit(30),
        )
        run = subprocess.run(
            ["vvp", "sim"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
            timeout=time_limit(30),
        )
    rows = [
        list(map(int, line.split()[1:]))
        for line in run.stdout.splitlines()
        if line.startswith("TRACE ")
    ]
    assert len(rows) == len(drives) + 1
    assert rows[0] == [0, {16: 26, 32: 6554}[width], 0]
    return rows[1:]


def _rtl_q1616_trace(n_steps: int, current: float) -> list[TraceRow]:
    """Keep the independent high-precision trajectory under its original top name."""
    name = MODULE + "_q1616_trace"
    source = UniversalNeuron.from_schema(MODULE).to_verilog(
        module_name=name, data_width=32, fraction=16
    )
    drive = Q88(data_width=32, fraction=16).encode(current)
    return [
        (event, x / 65536, y / 65536)
        for event, x, y in _rtl_words(source, name, 32, [drive] * n_steps)
    ]


def _q88_reference(drives: list[int]) -> list[list[int]]:
    """Quantise each product separately and update both registers from the old state."""
    x, y = 26, 0
    result = []
    for drive in drives:
        fast = (((973 * x) >> 8) * (256 - x)) >> 8
        slow = (3 * (x - 128)) >> 8
        x, y = max(-512, min(512, fast - y + drive)), max(-32768, min(32767, y + slow))
        result.append([int(x >= 230), x, y])
    return result


def _boundary_drives() -> list[int]:
    """Target the three words around each clamp and the inclusive level threshold."""
    x, y = 26, 0
    drives = []
    for target in (-513, -512, -511, 229, 230, 231, 230, 229, 511, 512, 513):
        drives.append(target - ((((973 * x) >> 8) * (256 - x)) >> 8) + y)
        x, y = max(-512, min(512, target)), y + ((3 * (x - 128)) >> 8)
    return drives


def test_catalogue_q88() -> None:
    """Check the retained module and both public naming modes on shared inputs."""
    neuron = UniversalNeuron.from_schema(MODULE)
    explicit = neuron.to_verilog(module_name=MODULE, data_width=16, fraction=8)
    default = neuron.to_verilog(data_width=16, fraction=8)
    drives = _boundary_drives()
    expected = _q88_reference(drives)
    assert [row[0] for row in expected[3:8]] == [0, 1, 1, 1, 0]
    assert _rtl_words(RTL.read_text(encoding="utf-8"), MODULE, 16, drives) == expected
    assert _rtl_words(explicit, MODULE, 16, drives) == expected
    assert _rtl_words(default, DEFAULT_MODULE, 16, drives) == expected


def _stress_drives() -> list[int]:
    """Exercise wide sums and hold the slow state against its signed lower limit."""
    return [32767, -32768] + _boundary_drives() + [-32768] * 4110 + [32767]


def test_emitted_q88_saturation() -> None:
    """Require widened arithmetic in current emission even where archived sums wrap."""
    source = UniversalNeuron.from_schema(MODULE).to_verilog(
        module_name=MODULE, data_width=16, fraction=8
    )
    drives = _stress_drives()
    expected = _q88_reference(drives)
    assert expected[0] == [1, 512, -2]
    assert expected[-2] == [0, -512, -32768]
    assert _rtl_words(source, MODULE, 16, drives) == expected


@pytest.mark.skipif(
    not shutil.which("gcc") or not shutil.which("rustc"), reason="Requires GCC and Rust"
)
def test_q88_kernels(tmp_path: Path) -> None:
    """Check generated C and Rust through reset with the same boundary and stress words."""
    model = UniversalNeuron.from_schema(MODULE).to_equation_neuron()
    for drives in (_boundary_drives(), _stress_drives()):
        assert kernel_words(model, drives, 16, 8, "lut-v1", tmp_path) == _q88_reference(drives)


def _hand_schema_trace(current: float, n_steps: int) -> tuple[list[TraceRow], dict[str, int]]:
    """Return exact hand/schema trace evidence and fast-map branch counts."""
    hand = SCClippedLogisticBurstingMapNeuron()
    toml_schema = UniversalNeuron.from_schema(SCHEMA_DIR / "sc_clipped_logistic_bursting_map.toml")
    json_schema = UniversalNeuron.from_schema(SCHEMA_DIR / "sc_clipped_logistic_bursting_map.json")
    trace: list[TraceRow] = []
    clamp_counts = {"low": 0, "interior": 0, "high": 0}

    for _step in range(n_steps):
        raw_x = hand.a * hand.x * (1.0 - hand.x) - hand.y + current
        branch = "low" if raw_x < -2.0 else "high" if raw_x > 2.0 else "interior"
        clamp_counts[branch] += 1
        hand_event = hand.step(current)
        assert int(bool(toml_schema.step(I=current))) == hand_event
        assert int(bool(json_schema.step(I=current))) == hand_event
        assert toml_schema.state == {"x": hand.x, "y": hand.y}
        assert json_schema.state == {"x": hand.x, "y": hand.y}
        trace.append((hand_event, hand.x, hand.y))

    return trace, clamp_counts


@pytest.mark.parametrize(
    ("current", "expected_events", "expected_clamps"),
    (
        (0.5, 2, {"low": 25, "interior": 5, "high": 0}),
        (1.0, 1, {"low": 28, "interior": 2, "high": 0}),
        (2.0, 1, {"low": 29, "interior": 0, "high": 1}),
    ),
    ids=("interior-and-low-clip", "low-clip", "both-clip-bounds"),
)
def test_q1616_short_window_trajectory(
    current: float,
    expected_events: int,
    expected_clamps: dict[str, int],
) -> None:
    """RTL must preserve the bounded event vector and track both coordinates."""
    n_steps = 30
    hand_trace, clamp_counts = _hand_schema_trace(current, n_steps)
    rtl_trace = _rtl_q1616_trace(n_steps, current)

    assert clamp_counts == expected_clamps
    assert [row[0] for row in hand_trace] == [row[0] for row in rtl_trace]
    assert sum(row[0] for row in rtl_trace) == expected_events
    for (_event, expected_x, expected_y), (_rtl_event, rtl_x, rtl_y) in zip(
        hand_trace, rtl_trace, strict=True
    ):
        assert rtl_x == pytest.approx(expected_x, abs=0.0004)
        assert rtl_y == pytest.approx(expected_y, abs=0.0004)


def test_q1616_declares_sensitive_boundary() -> None:
    """The ``I=0.05`` chaotic trajectory must remain outside the parity band."""
    hand_trace, _clamp_counts = _hand_schema_trace(current=0.05, n_steps=30)
    rtl_trace = _rtl_q1616_trace(n_steps=30, current=0.05)
    event_mismatches = sum(
        expected[0] != observed[0] for expected, observed in zip(hand_trace, rtl_trace, strict=True)
    )

    assert sum(row[0] for row in hand_trace) == 7
    assert sum(row[0] for row in rtl_trace) == 8
    assert event_mismatches == 7
