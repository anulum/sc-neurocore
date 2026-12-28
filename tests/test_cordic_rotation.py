# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Exhaustive signed Q8.8 rotation transactions

"""Verify the split rotation datapath against every wide-oracle result."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from sc_neurocore.compiler import cordic_latency, emit_cordic_verilog, evaluate_cordic
from tools.host_limits import time_limit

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
        timeout=time_limit(60),
    )
    run = subprocess.run(
        ["vvp", "sim"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=time_limit(240),
        check=False,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert "verified 65536 words" in " ".join(run.stdout.split())


def test_pipeline_selection() -> None:
    """Reject invalid schedule requests without changing the serial default."""
    assert emit_cordic_verilog("sin") == emit_cordic_verilog("sin", pipelined=False)
    invalid: Any = 1
    with pytest.raises(TypeError, match="pipelined"):
        emit_cordic_verilog("sin", pipelined=invalid)
    for operation in ("arctan", "atan2"):
        with pytest.raises(ValueError, match="Q8.8"):
            emit_cordic_verilog(operation, pipelined=True)
    with pytest.raises(ValueError, match="Q8.8"):
        emit_cordic_verilog("cos", fraction=7, pipelined=True)


_PIPELINE = """
module tb;
  reg clk = 0, rst = 1, valid = 0, ready = 0;
  reg [15:0] arg;
  wire accept, present;
  wire signed [15:0] result;
  reg [15:0] expected [0:1023];
  integer sent, received, cycle;
  reg blocked = 0;
  always #1 clk = ~clk;
  cordic_unit dut(clk, rst, valid, accept, arg, present, ready, result);

  initial begin
    $readmemh("expected.hex", expected);
    @(negedge clk);
    rst = 0;
    valid = 1;
    arg = 16'h8000;
    for (cycle = 0; cycle < 120; cycle = cycle + 1) begin
      #0;
      if (accept !== (cycle == 0 || cycle == 44)) $fatal(1, "capacity");
      if (present !== (cycle >= 84)) $fatal(1, "initial latency");
      if (present && result !== expected[0]) $fatal(1, "held result");
      @(negedge clk);
      arg = 16'h7fff;
    end
    rst = 1;
    #0;
    if (present !== 0 || accept !== 0) $fatal(1, "reset handshake");
    @(negedge clk);
    if (result !== 0) $fatal(1, "reset output");
    rst = 0;
    sent = 0;
    received = 0;
    for (cycle = 0; cycle < 100000 && received < 1024; cycle = cycle + 1) begin
      valid = sent < 1024;
      arg = 16'h8000 + sent * 40503;
      ready = cycle < 1000 || cycle % 257 >= 110;
      #0;
      if (cycle < 1000 && accept !== (cycle % 44 == 0)) $fatal(1, "interval");
      if (cycle < 1000 && present !== (cycle >= 84 && (cycle-84)%44 == 0))
        $fatal(1, "valid");
      if (blocked && present !== 1) $fatal(1, "lost valid during stall");
      blocked = present && !ready;
      if (present) begin
        if (received >= sent || result !== expected[received]) $fatal(1, "order");
        if (ready) received = received + 1;
      end
      if (valid && accept) sent = sent + 1;
      if (sent - received > 2) $fatal(1, "overflow");
      @(negedge clk);
    end
    if (received != 1024 || sent != received || present !== 0) $fatal(1, "drain");
    $finish;
  end
endmodule
"""


@pytest.mark.parametrize("function", ("sin", "cos"))
def test_pipeline_flow_control(tmp_path: Path, function: str) -> None:
    """Flush two occupied stages, then check ordered retirement through stalls."""
    source = emit_cordic_verilog(function, pipelined=True)
    (tmp_path / "unit.v").write_text(source, encoding="utf-8")
    (tmp_path / "tb.v").write_text(_PIPELINE, encoding="utf-8")
    with (tmp_path / "expected.hex").open("w", encoding="utf-8") as words:
        for index in range(1024):
            value = (index * 40503 & 65535) - 32768
            expected = evaluate_cordic(function, value, data_width=16, fraction=8)
            words.write(f"{expected & 65535:04x}\n")
    subprocess.run(
        ["iverilog", "-g2012", "-s", "tb", "-o", "sim", "unit.v", "tb.v"],
        cwd=tmp_path,
        check=True,
        timeout=time_limit(60),
    )
    subprocess.run(["vvp", "sim"], cwd=tmp_path, check=True, timeout=time_limit(60))


def test_recorded_rotation_schedules() -> None:
    """Bind timing and interval records to the RTL emitted by the public API."""
    path = Path(__file__).resolve().parents[1] / "benchmarks/results/bench_cordic_q8_8.json"
    records = json.loads(path.read_text(encoding="utf-8"))["records"]
    for function in ("sin", "cos"):
        for pipelined, lowering, interval in (
            (False, "cordic", 85),
            (True, "cordic-pipelined", 44),
        ):
            (record,) = (
                row
                for row in records
                if row["operation"] == function and row["lowering"] == lowering
            )
            source = emit_cordic_verilog(function, pipelined=pipelined)
            assert record["rtl_sha256"] == hashlib.sha256(source.encode()).hexdigest()
            assert record["latency_edges"] == cordic_latency(function, data_width=16, fraction=8)
            assert record["initiation_interval_edges"] == interval
            assert record["route"]["achieved_mhz"] > 0
