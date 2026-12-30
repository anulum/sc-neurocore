# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Q8.8 compatibility checks for the repetitive reset LIF

"""Exercise the historical sc_lapicque top and the current compatibility emitter."""

from __future__ import annotations

import math
import shutil
import subprocess
from pathlib import Path

import pytest

from sc_neurocore.neurons.models.lapicque import SCLapicqueLIFNeuron
from sc_neurocore.neurons.universal_dsl import UniversalNeuron
from tests.bit_true_drive_support import kernel_words
from tools.host_limits import time_limit

_CATALOGUE = Path(__file__).resolve().parents[1] / "hdl/formal/catalogue/sc_lapicque.v"
_SCHEMA = "sc_lapicque_lif"
# 271, 272 and 273 whole quotient words give updates 255, 256 and 257.
_BOUNDARY = [5439, 275, 295, 5440, 5460, -19, -20, 0, 32000]
_EXTREMES = [-32768, 32767, 32767, -32768] * 4


def _reference(drives: list[int]) -> list[list[int]]:
    """Apply signed division toward zero, then floor the Q8.8 product via arithmetic shift."""
    # The encoded -dt/tau is -12. Bin 127 starts at -1/8.
    z = -1 / 8
    gain = round(256 * math.expm1(z) / z)
    v = 0
    rows = []
    for drive in drives:
        difference = drive - v
        quotient = math.trunc(difference / 20)
        candidate = v + ((quotient * gain) >> 8)
        event = int(candidate >= 256)
        v = 0 if event else candidate
        rows.append([event, v])
    return rows


def _emit() -> str:
    """Bind the compatibility schema to the module interface and tables of the catalogue."""
    neuron = UniversalNeuron.from_schema(_SCHEMA)
    return neuron.to_verilog(
        module_name="sc_lapicque", data_width=16, fraction=8, function_lowering="lut-v1"
    )


def _simulate(source: str, drives: list[int], root: Path) -> list[list[int]]:
    """Check the exponential bin before every clock and both public outputs after it."""
    (root / "dut.v").write_text(source, encoding="utf-8")
    (root / "stim.hex").write_text("".join(f"{word & 65535:04x}\n" for word in drives))
    bench = f"""`timescale 1ns/1ps
module tb;
reg clk=0, rst_n=0;
reg signed [15:0] drives[0:{len(drives) - 1}];
reg signed [15:0] drive;
wire signed [15:0] v;
wire spike;
integer i;
always #5 clk=~clk;
sc_lapicque dut(.clk(clk),.rst_n(rst_n),.I_t(drive),.spike_out(spike),.v_out(v));
initial begin
    $readmemh("stim.hex",drives);
    #11;
    if (spike !== 0 || v !== 0) $fatal(1,"initial reset");
    rst_n=1;
    for(i=0;i<{len(drives)};i=i+1) begin
        drive=drives[i];
        @(posedge clk);
        if (dut._exprel_lut5_arg !== -16'sd12 ||
            dut._exprel_lut5_idx !== 8'd127 ||
            dut._exprel_lut5_out !== 16'sd241) $fatal(1,"exprel mismatch");
        #1; $display("ROW %0d %0d",spike,v);
    end
    rst_n=0; #1;
    if (spike !== 0 || v !== 0) $fatal(1,"asynchronous reset");
    $finish;
end
endmodule
"""
    (root / "tb.v").write_text(bench)
    subprocess.run(
        ["iverilog", "-g2012", "-s", "tb", "-o", "sim", "dut.v", "tb.v"],
        cwd=root,
        check=True,
        timeout=time_limit(30),
    )
    run = subprocess.run(
        ["vvp", "sim"], cwd=root, check=True, capture_output=True, text=True, timeout=time_limit(30)
    )
    rows = [
        list(map(int, line.split()[1:]))
        for line in run.stdout.splitlines()
        if line.startswith("ROW ")
    ]
    assert len(rows) == len(drives)
    return rows


def test_reset_lif_quantized_threshold(tmp_path: Path) -> None:
    """Distinguish the quantised threshold from exact constant-current flow at dt=1 ms."""
    hand = SCLapicqueLIFNeuron()
    schema = UniversalNeuron.from_schema(_SCHEMA)
    assert hand.dt == schema.to_equation_neuron().dt == 1.0
    drive = _BOUNDARY[0] / 256
    assert drive * (-math.expm1(-1 / 20)) > 1.0
    assert hand.step(drive) == int(bool(schema.step(I=drive))) == 1
    assert hand.v == schema.state["v"] == 0.0
    expected = _reference(_BOUNDARY)
    assert expected[:5] == [[0, 255], [0, 255], [1, 0], [1, 0], [1, 0]]
    for source in (_CATALOGUE.read_text(encoding="utf-8"), _emit()):
        assert _simulate(source, _BOUNDARY, tmp_path) == expected


def test_wide_difference_before_division(tmp_path: Path) -> None:
    """Require a widened current minus voltage before division on alternating extremes."""
    assert _simulate(_emit(), _EXTREMES, tmp_path) == _reference(_EXTREMES)


@pytest.mark.skipif(
    not shutil.which("gcc") or not shutil.which("rustc"), reason="Requires GCC and Rust"
)
def test_reset_lif_compiled_words(tmp_path: Path) -> None:
    """Compare the generated C and Rust kernels to both signed traces across reset."""
    model = UniversalNeuron.from_schema(_SCHEMA).to_equation_neuron()
    for drives in (_BOUNDARY, _EXTREMES):
        assert kernel_words(model, drives, 16, 8, "lut-v1", tmp_path) == _reference(drives)
