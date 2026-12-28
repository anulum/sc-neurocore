# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Signals that cross between clocks leave from a register

"""Hold the clock-crossing primitives, and every design built from them, to one rule.

A signal that another clock samples has to come straight from a register, and a second
register has to follow the one that samples it. The netlists come from Yosys. A simulation
without gate delays cannot show a signal that breaks the rule.
"""

from __future__ import annotations

from pathlib import Path
import re
import shutil
import subprocess

import pytest

from sc_neurocore.chiplet import (
    ChipletDie,
    ChipletGenerator,
    ChipletTopology,
    InterposerLink,
)
from tests.clock_crossing_netlist import Netlist

from tools.host_limits import time_limit

HDL = Path(__file__).resolve().parents[1] / "hdl"
PRIMITIVES = HDL / "sc_cdc_primitives.v"

needs_yosys = pytest.mark.skipif(not shutil.which("yosys"), reason="Yosys is not installed")
needs_icarus = pytest.mark.skipif(not shutil.which("iverilog"), reason="Icarus is not installed")


@needs_yosys
@pytest.mark.parametrize("exponent", [1, 2, 3, 4, 5])
def test_the_pointers_of_the_queue_leave_their_clocks_from_registers(
    tmp_path: Path, exponent: int
) -> None:
    """Every bit of both pointers goes from one register to the first of a pair."""
    design = Netlist(tmp_path, [PRIMITIVES], "sc_async_fifo", DEPTH_LOG2=exponent, DATA_WIDTH=8)
    crossings, memory_readers = design.crossings()
    assert len(crossings) == 2 * (exponent + 1)
    assert [found for found in crossings if not (found.direct and found.followed)] == []
    assert all(len(found.sources) == 1 and found.marked for found in crossings)
    assert memory_readers == set()


@needs_yosys
@pytest.mark.parametrize("pointer", ["rd_ptr_gray_wr", "wr_ptr_gray_rd"])
def test_a_flag_from_the_first_register_is_found(tmp_path: Path, pointer: str) -> None:
    """The bench and the proof cannot see this fault: their first register never hesitates."""
    lines = PRIMITIVES.read_text(encoding="utf-8").splitlines()
    (flag,) = (n for n, line in enumerate(lines) if "assign" in line and f"{pointer}[1]" in line)
    lines[flag] = lines[flag].replace(f"{pointer}[1]", f"{pointer}[0]")
    source = tmp_path / "hasty.v"
    source.write_text("\n".join(lines), encoding="utf-8")
    crossings, _ = Netlist(tmp_path, [source], "sc_async_fifo").crossings()
    hasty = {found.reader.split("[")[0] for found in crossings if not found.followed}
    assert hasty == {pointer}


@needs_yosys
@pytest.mark.parametrize(
    ("second_clock", "direct", "followed"),
    [
        ("first <= count ^ (count >> 1); second <= first;", False, True),
        ("first <= count; second <= {first[1], ^first};", True, False),
        ("first <= count; second <= 0; late <= first;", True, True),
    ],
    ids=["a gate before it", "a gate behind it", "two registers"],
)
def test_the_rule_sees_what_it_is_there_for(
    tmp_path: Path, second_clock: str, direct: bool, followed: bool
) -> None:
    """The check itself has to tell a safe crossing from the two faults."""
    source = tmp_path / "trial.v"
    source.write_text(
        "module trial(input a, input b, output reg [1:0] second, output reg [1:0] late);\n"
        "reg [1:0] count = 0; reg [1:0] first;\n"
        "always @(posedge a) count <= count + 1'b1;\n"
        f"always @(posedge b) begin {second_clock} end\n"
        "endmodule\n",
        encoding="utf-8",
    )
    crossings, _ = Netlist(tmp_path, [source], "trial").crossings()
    assert len(crossings) == 2
    assert {(found.direct, found.followed) for found in crossings} == {(direct, followed)}
    assert not any(found.marked for found in crossings)


@needs_yosys
@pytest.mark.parametrize("decorrelate_links", [False, True])
def test_a_generated_bridge_crosses_only_through_its_queue(
    tmp_path: Path, decorrelate_links: bool
) -> None:
    """Between the clocks of two dies, only the pointers and the stored words cross."""
    topology = ChipletTopology(
        dies=[ChipletDie(die_id=0, clock_mhz=200.0), ChipletDie(die_id=1, clock_mhz=80.0)],
        links=[InterposerLink(0, 1, latency_ns=40.0)],
    )
    output = ChipletGenerator().generate(topology, decorrelate_links=decorrelate_links)
    bridge = tmp_path / "bridge.sv"
    bridge.write_text(output.link_bridges[(0, 1)], encoding="utf-8")
    design = Netlist(tmp_path, [PRIMITIVES, bridge], "sc_chiplet_bridge_0_to_1")
    crossings, memory_readers = design.crossings()
    assert [found for found in crossings if not (found.direct and found.followed)] == []
    assert {found.reader.split("[")[0] for found in crossings} == {
        "cdc_fifo.wr_ptr_gray_rd",
        "cdc_fifo.rd_ptr_gray_wr",
    }
    # Resolve every first sampler back to its driving register and top-level clocks.
    instance = output.top_sv.split("bridge_0_1_inst (")[1].split(");")[0]
    clocks = dict(re.findall(r"\.(\w+_clk)\((clk_die_\d+)\)", instance))
    assert clocks == {"src_clk": "clk_die_0", "dst_clk": "clk_die_1"}
    xdc = output.constraints_xdc.splitlines()
    bits = {name: bit for bit, name in design.names.items()}
    assert len(crossings) == 8  # Two four-bit pointers for this link.
    for crossing in crossings:
        assert crossing.marked and len(crossing.sources) == 1
        capture, source = design.registers[bits[crossing.reader]]
        launch, _ = design.registers[source]
        assert design.names[source] in crossing.sources
        src = clocks[design.names[launch].removesuffix("[0]")]
        dst = clocks[design.names[capture].removesuffix("[0]")]
        assert src != dst
        bound = (
            f"set_max_delay -datapath_only -from [get_clocks {src}] -to [get_clocks {dst}] 5.000"
        )
        assert xdc.count(bound) == 1
    assert memory_readers == {"delay_pipe"}


@needs_yosys
def test_both_registers_of_the_single_bit_pair_are_marked(tmp_path: Path) -> None:
    """The tool has to know the pair, or it may place its registers far apart."""
    design = Netlist(tmp_path, [PRIMITIVES], "sc_sync_2ff")
    assert design.registers.keys() == design.marked
    assert len(design.marked) == 2


COUNTER_BENCH = """\
module bench;
    parameter WIDTH = 4;
    reg clk = 0, rst = 0, enable = 0;
    wire [WIDTH-1:0] gray, binary;
    reg [WIDTH-1:0] expected = 0, earlier, changed;
    integer i, steps = 0;
    sc_gray_counter #(.WIDTH(WIDTH)) dut (
        .clk(clk), .rst(rst), .enable(enable), .gray_out(gray), .binary_out(binary)
    );
    always #5 clk = ~clk;
    initial begin
        #1 rst = 1;
        @(negedge clk);
        for (i = 0; i < 400; i = i + 1) begin
            rst = (i == 200);
            enable = $urandom_range(1);
            earlier = gray;
            if (rst) expected = 0;
            else if (enable) expected = expected + 1'b1;
            @(negedge clk);
            changed = gray ^ earlier;
            if (binary !== expected) $fatal(1, "count %0d, expected %0d", binary, expected);
            if (gray !== (expected ^ (expected >> 1))) $fatal(1, "code %b of %b", gray, expected);
            if (!rst && ((changed != 0) != enable || (changed & (changed - 1'b1)) != 0))
                $fatal(1, "%b follows %b", gray, earlier);
            if (!rst && enable) steps = steps + 1;
        end
        if (steps < 100) $fatal(1, "only %0d steps", steps);
        $display("PASS");
        $finish(0);
    end
endmodule
"""


@needs_icarus
@pytest.mark.parametrize("width", [1, 2, 3, 6])
def test_the_code_follows_the_count_in_the_same_cycle(tmp_path: Path, width: int) -> None:
    """One bit changes with each step, also when the count starts again."""
    bench = tmp_path / "bench.sv"
    bench.write_text(COUNTER_BENCH, encoding="utf-8")
    build = ["iverilog", "-g2012", f"-Pbench.WIDTH={width}", "-o", "bench.vvp"]
    subprocess.run(
        [*build, str(PRIMITIVES), str(bench)], cwd=tmp_path, check=True, timeout=time_limit(60)
    )
    done = subprocess.run(
        ["vvp", "-n", "bench.vvp"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=time_limit(60),
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stdout.splitlines()[-1] == "PASS"
