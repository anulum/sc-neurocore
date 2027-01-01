# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestSpintronicVerilogGenerator from former test_spintronic_mapper.py

"""Focused suite: TestSpintronicVerilogGenerator from former test_spintronic_mapper.py."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from sc_neurocore.spintronic.spintronic_mapper import (
    SpintronicTech,
    SpintronicVerilogGenerator,
)
from tools.host_limits import time_limit


def _simulate(
    folder: Path, source: str, weights: np.ndarray[Any, Any], bits: np.ndarray[Any, Any]
) -> np.ndarray[Any, Any]:
    """Program ``dut``, reset it, send the bits and return the sums of its rows."""
    rows, cols = weights.shape
    program = "\n".join(
        f"        row = {r}; col = {c}; weight = {int(w)}; @(negedge clk);"
        for (r, c), w in np.ndenumerate(weights)
    )
    words = "".join("".join("01"[int(b)] for b in row[::-1]) + "\n" for row in bits)
    (folder / "bits.txt").write_text(words, encoding="utf-8")
    bench = f"""
module tb;
    reg clk = 0, rst_n = 1, clear = 0, valid = 0, prog = 1;
    reg [{max(rows - 1, 1).bit_length() - 1}:0] row;
    reg [{max(cols - 1, 1).bit_length() - 1}:0] col;
    reg signed [15:0] weight;
    reg [{cols - 1}:0] words [0:{len(bits) - 1}];
    reg [{cols - 1}:0] bits = 0;
    wire [{32 * rows - 1}:0] sums;
    dut u (.clk(clk), .rst_n(rst_n), .clear(clear), .valid(valid), .bits_in(bits),
        .mac_out(sums), .prog_row(row), .prog_col(col),
        .prog_weight(weight), .prog_en(prog));
    always #5 clk = ~clk;
    integer i;
    initial begin
        $readmemb("bits.txt", words);
{program}
        prog = 0; rst_n = 0; @(negedge clk) rst_n = 1; valid = 1;
        for (i = 0; i < {len(bits)}; i = i + 1) begin bits = words[i]; @(negedge clk); end
        valid = 0; @(negedge clk);
        for (i = 0; i < {rows}; i = i + 1) $display("%0d", $signed(sums[32 * i +: 32]));
        clear = 1; @(negedge clk) $display("%0d", sums);
        $finish;
    end
endmodule
"""
    (folder / "dut.sv").write_text(source + bench, encoding="utf-8")
    for command in (["iverilog", "-g2012", "-o", "dut.vvp", "dut.sv"], ["vvp", "dut.vvp"]):
        done = subprocess.run(
            command, cwd=folder, capture_output=True, text=True, check=True, timeout=time_limit(60)
        )
    *sums, cleared = done.stdout.splitlines()[: rows + 1]
    assert cleared == "0"
    return np.array(sums, dtype=int)


class TestSpintronicVerilogGenerator:
    """Generating Verilog for a spintronic array."""

    def test_generate(self) -> None:
        """The module carries the array's rows and columns."""
        v = SpintronicVerilogGenerator.generate(
            "sc_spin_array",
            8,
            16,
            SpintronicTech.SOT_MRAM,
        )
        assert "module sc_spin_array" in v
        assert "ROWS = 8" in v
        assert "COLS = 16" in v

    def test_has_programming_interface(self) -> None:
        """The module exposes its weight programming ports."""
        v = SpintronicVerilogGenerator.generate(
            "test",
            4,
            4,
            SpintronicTech.SKYRMION,
        )
        assert "prog_en" in v
        assert "prog_weight" in v

    @pytest.mark.skipif(shutil.which("iverilog") is None, reason="needs Icarus Verilog")
    @pytest.mark.parametrize(("rows", "cols"), [(1, 1), (3, 18)])
    def test_the_circuit_multiplies_by_the_programmed_weights(
        self, tmp_path: Path, rows: int, cols: int
    ) -> None:
        """Every sum is the one of the same arithmetic in Python and near the product."""
        rng = np.random.default_rng(8)
        weights = rng.integers(-300, 301, (rows, cols))
        bits = rng.random((4096, cols)) < rng.random(cols)
        source = SpintronicVerilogGenerator.generate("dut", rows, cols, SpintronicTech.STT_MTJ)
        sums = _simulate(tmp_path, source, weights, bits)
        state, expected = 0xACE1, np.zeros(rows, dtype=int)
        for row in bits:
            threshold = np.array(
                [((state >> c % 16) | (state << 16 - c % 16)) & 255 for c in range(cols)]
            )
            expected += (np.sign(weights) * (row & (threshold < np.abs(weights)))).sum(axis=1)
            feedback = (state >> 15 ^ state >> 13 ^ state >> 12 ^ state >> 10) & 1
            state = (state << 1 | feedback) & 0xFFFF
        np.testing.assert_array_equal(sums, expected)
        product = np.clip(weights / 256, -1, 1) @ bits.sum(axis=0)
        np.testing.assert_allclose(sums, product, atol=4096 * 0.04 * cols**0.5)

    def test_an_array_without_cells_is_refused(self) -> None:
        """There is no module without a row."""
        with pytest.raises(ValueError, match="needs rows and columns, got 0 × 4"):
            SpintronicVerilogGenerator.generate("dut", 0, 4, SpintronicTech.SKYRMION)
