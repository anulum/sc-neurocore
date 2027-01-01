# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests that synthesis keeps the copies of a tripled module

"""Synthesise tripled modules and count their registers; simulate one with a fault in a copy."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from sc_neurocore.hdl_gen.tmr_wrapper import generate_tmr_wrapper
from tests.package_copy import REPOSITORY
from tools.host_limits import time_limit

VOTER = REPOSITORY / "hdl" / "sc_tmr_voter.v"
#: The registers of the first follow the inputs alone, those of the second their own state too.
FOLLOWER = """module unit(input wire clk, input wire rst_n, input wire [3:0] a, output reg [3:0] q);
    always @(posedge clk or negedge rst_n) if (!rst_n) q <= 4'd0; else q <= ~a;
endmodule
"""
COUNTER = FOLLOWER.replace("q <= ~a", "q <= q + a")


def _sources(folder: Path, unit: str) -> list[str]:
    """Write the module and its wrapper; return the files of the design."""
    wrapper = generate_tmr_wrapper("unit", [("clk", 1), ("rst_n", 1), ("a", 4)], [("q", 4)])
    (folder / "unit.v").write_text(unit, encoding="utf-8")
    (folder / "unit_tmr.v").write_text(wrapper, encoding="utf-8")
    return [str(folder / "unit.v"), str(folder / "unit_tmr.v"), str(VOTER)]


@pytest.mark.skipif(shutil.which("yosys") is None, reason="Yosys is not on PATH")
@pytest.mark.parametrize("unit", [FOLLOWER, COUNTER], ids=["follower", "counter"])
def test_synthesis_keeps_three_sets_of_registers(tmp_path: Path, unit: str) -> None:
    """Although the flow dissolves the hierarchy, each copy keeps its four registers."""
    result = tmp_path / "netlist.json"
    script = (
        f"read_verilog {' '.join(_sources(tmp_path, unit))}; synth -flatten -top unit_tmr;"
        f" write_json {result}"
    )
    subprocess.run(["yosys", "-q", "-p", script], check=True, timeout=time_limit(120))
    modules = json.loads(result.read_text(encoding="utf-8"))["modules"]

    def registers(name: str) -> int:
        """Count the registers below a module of the netlist."""
        kinds = [cell["type"] for cell in modules[name]["cells"].values()]
        return sum(registers(kind) if kind in modules else "DFF" in kind for kind in kinds)

    assert registers("unit_tmr") == 12


@pytest.mark.skipif(shutil.which("iverilog") is None, reason="Icarus Verilog is not on PATH")
def test_a_fault_in_one_copy_does_not_reach_the_output(tmp_path: Path) -> None:
    """Two copies outvote the third, and the error flag names the output that disagrees."""
    bench = tmp_path / "tb.v"
    bench.write_text(
        """module tb;
    reg clk = 0, rst_n = 0;
    wire [3:0] q;
    wire error;
    unit_tmr dut (.clk(clk), .rst_n(rst_n), .a(4'd1), .q(q), .q_tmr_error(error));
    always #5 clk = ~clk;
    initial begin
        @(negedge clk) rst_n = 1;
        repeat (3) @(negedge clk);
        $display("SEEN %0d %0d", q, error);
        dut.replica_1.q = 4'd12;
        #1 $display("SEEN %0d %0d", q, error);
        $finish(0);
    end
endmodule
""",
        encoding="utf-8",
    )
    program = tmp_path / "tb.out"
    command = ["iverilog", "-g2012", "-s", "tb", "-o", str(program)]
    subprocess.run(
        [*command, *_sources(tmp_path, COUNTER), str(bench)], check=True, timeout=time_limit(60)
    )
    ended = subprocess.run(
        ["vvp", "-n", str(program)],
        capture_output=True,
        text=True,
        check=True,
        timeout=time_limit(60),
    )
    seen = [line for line in ended.stdout.splitlines() if line.startswith("SEEN")]
    assert seen == ["SEEN 3 0", "SEEN 3 1"]
