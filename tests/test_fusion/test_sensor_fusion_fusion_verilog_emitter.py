# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestFusionVerilogEmitter from former test_sensor_fusion.py

"""Focused suite: TestFusionVerilogEmitter from former test_sensor_fusion.py."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from sc_neurocore.fusion.sensor_fusion import (
    FusionVerilogEmitter,
)
from tools.host_limits import time_limit


def _simulate(
    folder: Path, words: list[int], width: int, attention: bool, valid: int
) -> tuple[int, float]:
    """Feed the same words 4096 times; return the number of answers and their mean of ones.

    The first answer must come two cycles after the first word.
    """
    n = len(words)
    data = ", ".join(f"{width}'d{word}" for word in reversed(words))
    bench = f"""
module tb;
    logic clk = 0, rst_n = 0, valid_out;
    logic [{n - 1}:0] valid = 0;
    wire [{n * width - 1}:0] data = {{{data}}};
    logic [{width - 1}:0] out;
    dut u (.clk(clk), .rst_n(rst_n), .aer_valid_in(valid), .aer_data_in(data),
           .aer_valid_out(valid_out), .fused_data_out(out));
    always #5 clk = ~clk;
    integer count = 0, ones = 0, step;
    initial begin
        @(negedge clk) rst_n = 1;
        for (step = 0; step < 4099; step = step + 1) begin
            valid = step < 4096 ? {n}'d{valid} : 0;
            @(negedge clk);
            if (step == 0 && valid_out) $fatal(1, "answer too early");
            if (valid_out) begin count = count + 1; ones = ones + $countones(out); end
        end
        $display("%0d %0d", count, ones);
        $finish;
    end
endmodule
"""
    source = FusionVerilogEmitter.emit("dut", n, width, use_attention=attention)
    (folder / "dut.sv").write_text(source + bench, encoding="utf-8")
    program = str(folder / "dut.vvp")
    for command in (
        ["iverilog", "-g2012", "-o", program, str(folder / "dut.sv")],
        ["vvp", program],
    ):
        done = subprocess.run(
            command, capture_output=True, text=True, check=True, timeout=time_limit(60)
        )
    count, ones = (int(number) for number in done.stdout.splitlines()[0].split())
    return count, ones / max(count, 1)


class TestFusionVerilogEmitter:
    """SystemVerilog emitted for sensor fusion."""

    def test_emit_contains_module(self) -> None:
        """The emitted text is a complete fusion module."""
        sv = FusionVerilogEmitter.emit()
        assert "module sc_multimodal_fusion" in sv
        assert "endmodule" in sv

    def test_emit_custom_streams(self) -> None:
        """The stream count and bitstream width reach the parameters."""
        sv = FusionVerilogEmitter.emit(num_streams=6, bitstream_width=32)
        assert "STREAMS      = 6" in sv
        assert "BITSTREAM_W  = 32" in sv

    def test_emit_attention_mode(self) -> None:
        """Attention mode emits the stochastic AND coincidence."""
        sv = FusionVerilogEmitter.emit(use_attention=True)
        assert "SC-AND" in sv or "coincidence" in sv

    def test_emit_or_mode(self) -> None:
        """Without attention the module fuses by OR."""
        sv = FusionVerilogEmitter.emit(use_attention=False)
        assert "OR fusion" in sv

    def test_emit_custom_name(self) -> None:
        """A custom module name names the module."""
        sv = FusionVerilogEmitter.emit(module_name="my_fusion")
        assert "module my_fusion" in sv

    def test_lfsr_decorrelation_present(self) -> None:
        """The module decorrelates with an LFSR."""
        sv = FusionVerilogEmitter.emit()
        assert "lfsr" in sv.lower()
        assert "decorr" in sv

    @pytest.mark.parametrize(("streams", "width"), [(0, 16), (4, 1)])
    def test_shapes_without_a_circuit_are_refused(self, streams: int, width: int) -> None:
        """Fusion needs a stream, and a rotation two bits."""
        with pytest.raises(ValueError, match=f"got {streams} and {width}"):
            FusionVerilogEmitter.emit(num_streams=streams, bitstream_width=width)

    @pytest.mark.skipif(shutil.which("iverilog") is None, reason="needs Icarus Verilog")
    @pytest.mark.parametrize("width", [8, 11])
    def test_the_circuit_multiplies_and_joins_the_shares_of_its_streams(
        self, tmp_path: Path, width: int
    ) -> None:
        """Simulated words have the product of the shares as AND, and only valid words join an OR."""
        words = [(1 << width) - 2, (1 << (width - 3)) - 1, (1 << (width - 2)) - 1]
        ones = [word.bit_count() for word in words]
        answers = {}
        for attention in (True, False):
            for valid in (0b111, 0b001, 0b000):
                answers[attention, valid] = _simulate(tmp_path, words, width, attention, valid)
        product = ones[0] * ones[1] * ones[2] / width**2
        count, mean = answers[True, 0b111]
        assert (count, mean) == (4096, pytest.approx(product, rel=0.05))
        assert answers[True, 0b001][0] == answers[True, 0b000][0] == answers[False, 0b000][0] == 0
        assert answers[False, 0b001] == (4096, ones[0])
        missing = np.prod([1.0 - one / width for one in ones])
        assert answers[False, 0b111] == (4096, pytest.approx(width * (1 - missing), rel=0.05))
