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

from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import subprocess
from typing import Any

import pytest

from sc_neurocore.chiplet import (
    ChipletDie,
    ChipletGenerator,
    ChipletTopology,
    InterposerLink,
)

HDL = Path(__file__).resolve().parents[1] / "hdl"
PRIMITIVES = HDL / "sc_cdc_primitives.v"

needs_yosys = pytest.mark.skipif(not shutil.which("yosys"), reason="Yosys is not installed")
needs_icarus = pytest.mark.skipif(not shutil.which("iverilog"), reason="Icarus is not installed")


@dataclass(frozen=True)
class Crossing:
    """One register bit that another clock reaches."""

    reader: str
    sources: frozenset[str]
    direct: bool
    followed: bool
    marked: bool


class Netlist:
    """The registers, gates and memories of a flat design, as Yosys sees them."""

    def __init__(self, folder: Path, sources: list[Path], top: str, **parameters: int) -> None:
        """Read the sources and keep their cells, with one number for each net."""
        values = "".join(f" -chparam {name} {value}" for name, value in parameters.items())
        script = (
            f"read_verilog -sv {' '.join(map(str, sources))}; hierarchy -check -top {top}{values};"
            " proc; flatten; memory_collect; opt_clean; write_json design.json"
        )
        done = subprocess.run(
            ["yosys", "-q", "-p", script], cwd=folder, capture_output=True, text=True, timeout=300
        )
        assert done.returncode == 0, done.stdout + done.stderr
        design = json.loads((folder / "design.json").read_text(encoding="utf-8"))["modules"]
        (module,) = (m for m in design.values() if int(m["attributes"].get("top", "0"), 2))
        self.names = {
            bit: f"{name}[{place}]"
            for name, net in module["netnames"].items()
            if not net["hide_name"]
            for place, bit in enumerate(net["bits"])
        }
        self.marked = {
            bit
            for net in module["netnames"].values()
            if net["attributes"].get("ASYNC_REG") == "TRUE"
            for bit in net["bits"]
        }
        self.registers: dict[int, tuple[int, int]] = {}
        self.memories: dict[int, frozenset[int]] = {}
        self.gates: dict[int, list[int]] = {}
        self.readers: dict[int, list[str]] = defaultdict(list)
        for name, cell in module["cells"].items():
            self._add(name, cell)

    def _add(self, name: str, cell: dict[str, Any]) -> None:
        """Store what drives each output bit of a cell."""
        nets = cell["connections"]
        inputs = [
            (port, place, bit)
            for port, bits in nets.items()
            if cell["port_directions"][port] == "input"
            for place, bit in enumerate(bits)
            if isinstance(bit, int)
        ]
        if "Q" in nets:
            assert cell["type"] in {"$dff", "$adff"}, cell["type"]
            for data, output in zip(nets["D"], nets["Q"], strict=True):
                self.registers[output] = (nets["CLK"][0], data)
                if isinstance(data, int):
                    self.readers[data].append(f"register {output}")
            inputs = [found for found in inputs if found[0] == "ARST"]
        elif cell["type"] == "$mem_v2":
            written = frozenset(bit for bit in nets["WR_CLK"] if isinstance(bit, int))
            address = [bit for port, _, bit in inputs if port == "RD_ADDR"]
            for output in nets["RD_DATA"]:
                self.memories[output] = written
                self.gates[output] = address
        else:
            for port, bits in nets.items():
                if cell["port_directions"][port] == "output":
                    self.gates.update((output, [bit for _, _, bit in inputs]) for output in bits)
        for port, _, bit in inputs:
            self.readers[bit].append(f"{name}.{port}")

    def _starts(self, bit: int) -> dict[int, frozenset[int]]:
        """Return the registers and memories behind a net, each with its clocks."""
        found: dict[int, frozenset[int]] = {}
        seen: set[int] = set()
        waiting = [bit]
        while waiting:
            net = waiting.pop()
            if net in seen:
                continue
            seen.add(net)
            if net in self.registers:
                found[net] = frozenset({self.registers[net][0]})
                continue
            if net in self.memories:
                found[net] = self.memories[net]
            waiting.extend(self.gates.get(net, []))
        return found

    def crossings(self) -> tuple[list[Crossing], set[str]]:
        """Return the bits that cross from a register, and the readers of a foreign memory."""
        crossings: list[Crossing] = []
        memory_readers: set[str] = set()
        for output, (clock, data) in self.registers.items():
            if not isinstance(data, int):
                continue
            foreign = {b for b, clocks in self._starts(data).items() if clocks - {clock}}
            if foreign & self.memories.keys():
                memory_readers.add(self.names[output].split("[")[0])
            if sources := foreign - self.memories.keys():
                after = self.readers[output]
                chained = len(after) == 1 and after[0].startswith("register ")
                second = int(after[0].split()[1]) if chained else -1
                crossings.append(
                    Crossing(
                        reader=self.names[output],
                        sources=frozenset(self.names[bit] for bit in sources),
                        direct=data in self.registers,
                        followed=chained and self.registers[second][0] == clock,
                        marked={output, second} <= self.marked,
                    )
                )
        return crossings, memory_readers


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
    subprocess.run([*build, str(PRIMITIVES), str(bench)], cwd=tmp_path, check=True, timeout=60)
    done = subprocess.run(
        ["vvp", "-n", "bench.vvp"], cwd=tmp_path, capture_output=True, text=True, timeout=60
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stdout.splitlines()[-1] == "PASS"
