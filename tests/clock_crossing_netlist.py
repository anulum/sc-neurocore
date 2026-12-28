# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Clock crossings of a netlist

"""Read from a Yosys netlist which register bits another clock reaches, and how."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
from typing import Any

from tools.host_limits import time_limit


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
            ["yosys", "-q", "-p", script],
            cwd=folder,
            capture_output=True,
            text=True,
            timeout=time_limit(300),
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
        self.resets: dict[int, int] = {}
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
                if "ARST" in nets:
                    self.resets[output] = nets["ARST"][0]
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
