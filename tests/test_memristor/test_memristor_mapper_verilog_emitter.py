# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestVerilogEmitter from former test_memristor_mapper.py

"""Focused suite: TestVerilogEmitter from former test_memristor_mapper.py."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sc_neurocore.memristor.memristor_mapper import (
    CompensationStrategy,
    MemristorMapper,
    MemristorTechnology,
    VerilogEmitter,
)
from tools.host_limits import time_limit


def _simulate(
    folder: Path, source: str, bits: np.ndarray[Any, Any], rows: int
) -> np.ndarray[Any, Any]:
    """Return the sums of module ``dut`` for each row of bits, read one clock cycle later."""
    words = "\n".join(
        f"        bits = {len(row)}'b{''.join(map(str, row[::-1]))}; @(negedge clk) show;"
        for row in bits
    )
    bench = f"""
module tb;
    logic clk = 0, rst_n = 0, valid;
    logic [{bits.shape[1] - 1}:0] bits = 0;
    wire [{17 * rows - 1}:0] sums;  // two arrays side by side need one bit more
    dut u (.clk(clk), .rst_n(rst_n), .i_bitstream(bits), .o_mac(sums), .o_valid(valid));
    always #5 clk = ~clk;
    integer i;
    task show; begin
        if (!valid) $fatal(1, "no answer");
        for (i = 0; i < {rows}; i = i + 1) $write("%0d ", sums[17 * i +: 17]);
        $write("\\n");
    end endtask
    initial begin
        @(negedge clk) rst_n = 1;
{words}
        $finish;
    end
endmodule
"""
    (folder / "dut.sv").write_text(source + bench, encoding="utf-8")
    program = str(folder / "dut.vvp")
    for command in (
        ["iverilog", "-g2012", "-o", program, str(folder / "dut.sv")],
        ["vvp", program],
    ):
        done = subprocess.run(
            command, capture_output=True, text=True, check=True, timeout=time_limit(60)
        )
    return np.array([line.split() for line in done.stdout.splitlines()[: len(bits)]], dtype=int)


class TestVerilogEmitter:
    """SystemVerilog emitted for memristor crossbars."""

    def test_emit_crossbar_module(self) -> None:
        """A crossbar module is emitted."""
        mapper = MemristorMapper(seed=42)
        w = np.random.default_rng(0).random((4, 4))
        result = mapper.map_weights(w)
        emitter = VerilogEmitter()
        sv = emitter.emit_crossbar(result.mappings[0])
        assert "module sc_memristor_crossbar" in sv
        assert "endmodule" in sv

    def test_emit_contains_spdx(self) -> None:
        """The module carries its SPDX header."""
        mapper = MemristorMapper(seed=42)
        w = np.random.default_rng(0).random((4, 4))
        result = mapper.map_weights(w)
        emitter = VerilogEmitter()
        sv = emitter.emit_crossbar(result.mappings[0])
        assert "SPDX-License-Identifier" in sv

    def test_emit_weight_parameters(self) -> None:
        """Each weight becomes a parameter."""
        mapper = MemristorMapper(seed=42)
        w = np.random.default_rng(0).random((4, 4))
        result = mapper.map_weights(w)
        emitter = VerilogEmitter()
        sv = emitter.emit_crossbar(result.mappings[0])
        assert "W_0_0" in sv
        assert "W_3_3" in sv

    def test_emit_compensation_lut(self) -> None:
        """The compensation table is emitted."""
        mapper = MemristorMapper(compensation=CompensationStrategy.LUT, seed=42)
        w = np.random.default_rng(0).random((4, 4))
        result = mapper.map_weights(w)
        emitter = VerilogEmitter()
        sv = emitter.emit_crossbar(result.mappings[0])
        assert "comp_lut" in sv

    def test_emit_no_comp_when_none(self) -> None:
        """Without a table the module says so."""
        mapper = MemristorMapper(compensation=CompensationStrategy.NONE, seed=42)
        w = np.random.default_rng(0).random((4, 4))
        result = mapper.map_weights(w)
        emitter = VerilogEmitter()
        sv = emitter.emit_crossbar(result.mappings[0])
        assert "No compensation LUT" in sv

    def test_emit_top_module(self) -> None:
        """A top module instantiates every tile."""
        mapper = MemristorMapper(max_crossbar_size=4, seed=42)
        w = np.random.default_rng(0).random((8, 8))
        result = mapper.map_weights(w)
        emitter = VerilogEmitter()
        sv = emitter.emit_top(result)
        assert "module sc_memristor_array" in sv
        assert "tile_0" in sv
        assert "tile_1" in sv

    def test_custom_bit_width(self) -> None:
        """A custom bit width sets the port width."""
        mapper = MemristorMapper(seed=42)
        w = np.random.default_rng(0).random((2, 2))
        result = mapper.map_weights(w)
        emitter = VerilogEmitter(bit_width=32)
        sv = emitter.emit_crossbar(result.mappings[0])
        assert "[31:0]" in sv

    def test_emit_technology_in_header(self) -> None:
        """The header names the technology."""
        mapper = MemristorMapper(technology=MemristorTechnology.PCM, seed=42)
        w = np.random.default_rng(0).random((4, 4))
        result = mapper.map_weights(w)
        emitter = VerilogEmitter()
        sv = emitter.emit_crossbar(result.mappings[0])
        assert "pcm" in sv

    @pytest.mark.skipif(shutil.which("iverilog") is None, reason="needs Icarus Verilog")
    @pytest.mark.parametrize("strategy", list(CompensationStrategy))
    def test_the_circuit_multiplies_the_matrix(
        self, tmp_path: Path, strategy: CompensationStrategy
    ) -> None:
        """Simulated sums are the real weights of the cells times the bits, in every row."""
        weights = np.random.default_rng(3).random((6, 7))
        result = MemristorMapper(max_crossbar_size=4, compensation=strategy).map_weights(weights)
        real = np.zeros(weights.shape)
        for m in result.mappings:
            rows, cols = m.weight_levels.shape
            wanted = 1e-6 + m.weight_levels * (1e-4 - 1e-6) / 15
            real[m.row_offset :, m.col_offset :][:rows, :cols] = (
                m.weight_levels / 15 * m.conductances / wanted * m.correction
            )
        bits = np.random.default_rng(4).integers(0, 2, (64, 7))
        sums = _simulate(tmp_path, VerilogEmitter().emit_top(result, "dut"), bits, 6) / 256
        np.testing.assert_allclose(sums, bits @ real.T, atol=7 / 256)
        programmed = bits @ (np.round(weights * 15) / 15).T
        error = float(np.abs(sums - programmed).max())
        assert error > 0.05 if strategy is CompensationStrategy.NONE else error <= 7 / 256

    def test_sums_that_do_not_fit_are_refused(self) -> None:
        """A row of full cells can need more bits than the sum has."""
        mapping = (
            MemristorMapper(max_crossbar_size=300, compensation=CompensationStrategy.NONE)
            .map_weights(np.ones((1, 300)))
            .mappings[0]
        )
        with pytest.raises(ValueError, match="need 17 bits, bit_width is 16"):
            VerilogEmitter().emit_crossbar(mapping)
        assert "output logic [16:0] o_mac" in VerilogEmitter(bit_width=17).emit_crossbar(mapping)

    def test_widths_and_results_without_a_circuit_are_refused(self) -> None:
        """Fractional bits are part of the width, and an array needs cells."""
        with pytest.raises(ValueError, match="got 9 of 8"):
            VerilogEmitter(bit_width=8, frac_bits=9)
        with pytest.raises(ValueError, match="no crossbar"):
            VerilogEmitter().emit_top(MemristorMapper().map_weights(np.zeros((0, 3))))
