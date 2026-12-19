# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Exhaustive signed Q8.8 rotation transactions

"""Verify the split rotation datapath against every wide-oracle result."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from sc_neurocore.compiler import cordic_latency, emit_cordic_verilog, evaluate_cordic

_BENCH = """
module tb;
  reg clk = 0, rst = 1, in_valid = 0;
  wire in_ready, out_valid;
  reg signed [15:0] argument0;
  wire signed [15:0] result;
  reg [15:0] expected[0:65535];
  integer i, k;
  always #1 clk = ~clk;
  cordic_unit dut(clk, rst, in_valid, in_ready, argument0, out_valid, 1'b1, result);

  initial begin
    $readmemh("expected.hex", expected);
    @(negedge clk);
    rst = 0;
    // Abort after storing the first shift pair, before applying it.
    argument0 = 16'h8000;
    in_valid = 1;
    @(negedge clk);
    in_valid = 0;
    repeat (45) @(negedge clk);
    rst = 1;
    @(negedge clk);
    rst = 0;
    #0;
    for (i = 0; i < 65536; i = i + 1) begin
      if (in_ready !== 1 || out_valid !== 0) $fatal(1, "not idle at %d", i);
      argument0 = i[15:0];
      in_valid = 1;
      @(negedge clk);
      in_valid = 0;
      for (k = 0; k < 83; k = k + 1) begin
        if (out_valid !== 0) $fatal(1, "early result at %d", i);
        @(negedge clk);
      end
      if (out_valid !== 1 || result !== expected[i])
        $fatal(1, "input %h expected %h received %h", argument0, expected[i], result);
      @(negedge clk);
    end
    $display("verified %d words", i);
    $finish;
  end
endmodule
"""


@pytest.mark.parametrize("function", ("sin", "cos"))
def test_every_q8_8_rotation(tmp_path: Path, function: str) -> None:
    """Exercise reset between shift and add, then check every code and valid edge."""
    assert cordic_latency(function, data_width=16, fraction=8) == 83
    source = emit_cordic_verilog(function, data_width=16, fraction=8)
    (tmp_path / "unit.v").write_text(source, encoding="utf-8")
    (tmp_path / "tb.v").write_text(_BENCH, encoding="utf-8")
    with (tmp_path / "expected.hex").open("w", encoding="utf-8") as words:
        for code in range(65536):
            value = code if code < 32768 else code - 65536
            expected = evaluate_cordic(function, value, data_width=16, fraction=8)
            words.write(f"{expected & 0xFFFF:04x}\n")
    subprocess.run(
        ["iverilog", "-g2012", "-s", "tb", "-o", "sim", "unit.v", "tb.v"],
        cwd=tmp_path,
        check=True,
        timeout=60,
    )
    run = subprocess.run(
        ["vvp", "sim"], cwd=tmp_path, capture_output=True, text=True, timeout=240, check=False
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert "verified 65536 words" in " ".join(run.stdout.split())
