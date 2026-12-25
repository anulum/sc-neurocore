# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Circuits in the masks compared by KLayout, with a small deck

"""Compare masks with known faults to their netlist, and see how a comparison can fail."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest

from sc_neurocore.asic_flow.asic_flow import (
    CircuitDevice,
    ComparisonDeck,
    DesignParams,
    PDKConfig,
    PDKType,
    SignoffGenerator,
)
from tests.test_asic_flow.gds_format import (
    Label,
    Placement,
    Structure,
    rectangle,
    write_structures,
)
from tools.host_limits import time_limit

needs_klayout = pytest.mark.skipif(not shutil.which("klayout"), reason="klayout not installed")

DECK = """\
source($masks, $cell)
report_lvs($result)
threads($cores.to_i)
deep
puts "threads #{$cores}"
active, poly, cut, wire = input(1, 0), input(2, 0), input(3, 0), input(4, 0)
ends, bulk = active - poly, polygon_layer
extract_devices(mos4("nfet"), { "SD" => ends, "G" => active & poly, "W" => bulk,
                                "tS" => ends, "tD" => ends, "tG" => poly })
connect(ends, cut)
connect(poly, cut)
connect(cut, wire)
connect(wire, labels(4, 1))
connect_global(bulk, $substrate)
connect_implicit("*")
netlist.make_top_level_pins
netlist.purge
schematic($netlist)
"""
RULES = ComparisonDeck(
    script="$PDK_ROOT/circuits.lvs",
    cell_circuits="$PDK_ROOT/cells.spice",
    devices=tuple(
        CircuitDevice(model, "M", "nfet", (("w", "W", 1e-6), ("l", "L", 1e-6)))
        for model in ("fet", "fet_special")
    ),
    settings=(("result_format", "db"),),
    left_out="clamps",
    unseen=("clamp",),
    markers=(((1, 5), (1, 0)),),
    masks_setting="masks",
    netlist_setting="netlist",
    report_setting="result",
    top_setting="cell",
    threads_setting="cores",
    ground_setting="substrate",
)
CELLS = """\
* Three kinds of cells with a transistor, and two without one that the deck finds
.subckt SWITCH A B G GND
X0 A G B GND fet w=400000u l=200000u
.ends
.subckt HOLD A B G GND
X0 A G B GND
+ fet_special w=0.4 l=200m
.ends
.subckt FILL GND
.ends
.subckt PROTECT A GND
XD0 GND A clamp area=1 perim=2
.ends
"""
NETLIST = """\
* CDL Netlist
*.BUSDELIMITER [
.SUBCKT small in[0] out en GND
*.PININFO in[0]:I out:O en:I GND:B
X0 in[0] mid en GND SWITCH
X1 mid out
+ en GND SWITCH
X2 out GND en GND HOLD
X3 GND FILL
X4 in[0] GND PROTECT
.ENDS small
"""
#: The same circuits as the deck reads them, without the cells that hold nothing for it.
PLAIN = """\
* same circuit
.SUBCKT SWITCH A B G GND
M0 A G B GND nfet W=0.4U L=0.2U
.ENDS
.SUBCKT HOLD A B G GND
M0 A G B GND nfet W=0.4U L=0.2U
.ENDS
.SUBCKT small in[0] out en GND
X0 in[0] mid en GND SWITCH
X1 mid out en GND SWITCH
X2 out GND en GND HOLD
.ENDS
"""
WIRE, NAMES, CUT = (4, 0), (4, 1), (3, 0)
REPORT, DATABASE = "lvs_small.txt", "lvs_small.lvsdb"


def _switch(active: tuple[int, int], length: int = 200) -> Structure:
    """Draw a transistor of 400 nm width with its three contacts."""
    middle = 500 + length // 2
    return Structure(
        [
            rectangle(active, (0, 0, 800 + length, 400)),
            rectangle((2, 0), (middle - length // 2 - 100, -200, middle + length // 2 - 100, 800)),
            *(rectangle(CUT, (at, 100, at + 200, 300)) for at in (100, 500 + length)),
            *(rectangle(WIRE, (at - 50, 50, at + 250, 350)) for at in (100, 500 + length)),
            rectangle(CUT, (450, 650, 550, 750)),
            rectangle(WIRE, (400, 600, 600, 780)),
        ]
    )


def _masks(length: int = 200) -> dict[str, Structure]:
    """Draw the netlist: three transistors in a row."""
    design = Structure(
        [
            rectangle(WIRE, (550, 50, 2350, 350)),
            rectangle(WIRE, (2550, 50, 4350, 350)),
            rectangle(WIRE, (400, 600, 4600, 780)),
            rectangle(WIRE, (4550, 50, 5300, 350)),
        ],
        [
            Placement("SWITCH", (0, 0)),
            Placement("SWITCH", (2000, 0)),
            Placement("HOLD", (4000, 0)),
            Placement("FILL", (6000, 0)),
        ],
        [
            Label(NAMES, (200, 200), "in[0]"),
            Label(NAMES, (3500, 200), "out"),
            Label(NAMES, (2000, 700), "en"),
            Label(NAMES, (5100, 200), "GND"),
        ],
    )
    return {
        "SWITCH": _switch((1, 0), length),
        "HOLD": _switch((1, 5)),
        "FILL": Structure([rectangle((7, 0), (0, 0, 100, 100))]),
        "small": design,
    }


def _process(deck: ComparisonDeck | None) -> PDKConfig:
    """Describe a process with this deck."""
    physical = PDKConfig.from_pdk_type(PDKType.SKY130).physical_rules
    assert physical is not None
    return PDKConfig(
        pdk_type=PDKType.CUSTOM, physical_rules=replace(physical, comparison_deck=deck)
    )


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    """Give a folder with all inputs and the results of an older run."""
    (tmp_path / "circuits.lvs").write_text(DECK + "compare\n", encoding="utf-8")
    (tmp_path / "cells.spice").write_text(CELLS, encoding="utf-8")
    (tmp_path / "small_final.cdl").write_text(NETLIST, encoding="utf-8")
    write_structures(tmp_path / "small.gds", _masks())
    for name in (REPORT, DATABASE):
        (tmp_path / name).write_text("differences 0\n", encoding="utf-8")
    return tmp_path


def _compare(
    folder: Path, deck: ComparisonDeck | None = RULES, **environment: str
) -> subprocess.CompletedProcess[str]:
    """Run the script beside the masks and the netlist."""
    script = SignoffGenerator.generate_lvs_script(
        _process(deck), DesignParams(top_module="small", power_nets=["VDD", "GND"])
    )
    (folder / "lvs_check.sh").write_text(script, encoding="utf-8")
    kept = {name: value for name, value in os.environ.items() if name != "THREADS"}
    return subprocess.run(
        ["/usr/bin/env", "bash", "lvs_check.sh"],
        cwd=folder,
        env={**kept, "PDK_ROOT": str(folder), "TMPDIR": str(folder), **environment},
        capture_output=True,
        text=True,
        timeout=time_limit(600),
    )


def _refused(folder: Path, done: subprocess.CompletedProcess[str], reason: str) -> None:
    """Expect an error that gives the reason, and no report, not even an older one."""
    assert done.returncode == 1, done.stdout + done.stderr
    assert done.stderr.splitlines()[-1].startswith(f"error: {reason}"), done.stderr
    assert not (folder / REPORT).exists()
    assert not list(folder.glob("tmp.*"))


def _digest(path: Path) -> str:
    """Return the SHA-256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _swap_ports(cells: dict[str, Structure]) -> None:
    """Give two ports each other's name."""
    labels = cells["small"].labels
    labels[0], labels[1] = replace(labels[0], text="out"), replace(labels[1], text="in[0]")


def _join_wires(cells: dict[str, Structure]) -> None:
    """Draw a wire between two nets."""
    cells["small"].shapes.append(rectangle(WIRE, (1000, 300, 1200, 700)))


def _cut_wire(cells: dict[str, Structure]) -> None:
    """End a wire before it reaches the next cell."""
    cells["small"].shapes[0] = rectangle(WIRE, (550, 50, 1500, 350))


def _cut_port(cells: dict[str, Structure]) -> None:
    """Draw a port in two pieces that both have its name."""
    cells["small"].shapes[1:2] = [
        rectangle(WIRE, (2550, 50, 3300, 350)),
        rectangle(WIRE, (3400, 50, 4350, 350)),
    ]
    cells["small"].labels.append(Label(NAMES, (2700, 200), "out"))


def _remove_cell(cells: dict[str, Structure]) -> None:
    """Leave one transistor of the row out."""
    del cells["small"].placements[1]


def _stretch_gate(cells: dict[str, Structure]) -> None:
    """Draw a gate one step of 5 nm longer."""
    cells["SWITCH"].shapes[1] = rectangle((2, 0), (400, -200, 605, 800))


def _remove_name(cells: dict[str, Structure]) -> None:
    """Leave the name of one port out."""
    del cells["small"].labels[2]


@needs_klayout
class TestComparison:
    """The report says how the masks and the netlist differ."""

    def test_the_same_circuit_passes(self, folder: Path) -> None:
        """Count what was compared and name every file that was used."""
        done = _compare(folder)
        assert done.returncode == 0, done.stdout + done.stderr
        report = (folder / REPORT).read_text(encoding="utf-8")
        version = subprocess.run(["klayout", "-v"], capture_output=True, text=True).stdout.strip()
        assert report.splitlines() == [
            "differences 0",
            "circuits_compared 3",
            "cells_compared 3",
            "nets_compared 5",
            "ports_compared 4",
            "not_compared FILL 1",
            "not_compared PROTECT 1",
            f"masks_sha256 {_digest(folder / 'small.gds')}",
            f"netlist_sha256 {_digest(folder / 'small_final.cdl')}",
            f"cells_sha256 {_digest(folder / 'cells.spice')}",
            f"deck_sha256 {_digest(folder / 'circuits.lvs')}",
            f"tool {version}",
            "left_out clamps",
        ]
        assert SignoffGenerator.evaluate_lvs_report(report).passed
        assert not list(folder.glob("tmp.*"))

    @pytest.mark.parametrize(
        ("fault", "difference"),
        [
            (_swap_ports, "port in[0] OUT"),
            (_join_wires, "circuit small SMALL"),
            (_cut_wire, "circuit small SMALL"),
            (_cut_port, "port None OUT"),
            (_remove_cell, "circuit small SMALL"),
            (_stretch_gate, "circuit SWITCH SWITCH"),
            (_remove_name, "port None EN"),
        ],
    )
    def test_a_fault_in_the_masks_is_found(
        self, folder: Path, fault: Callable[[dict[str, Structure]], None], difference: str
    ) -> None:
        """One changed shape or name is enough, and the script ends with an error."""
        cells = _masks()
        fault(cells)
        write_structures(folder / "small.gds", cells)
        done = _compare(folder)
        assert done.returncode == 1, done.stdout
        report = (folder / REPORT).read_text(encoding="utf-8")
        verdict = SignoffGenerator.evaluate_lvs_report(report)
        assert not verdict.passed
        assert verdict.metric > 0.0
        assert f"difference {difference}" in report.splitlines()
        assert done.stderr == (
            f"error: the masks and the netlist differ (differences: {verdict.metric:g})\n"
        )

    def test_nets_and_cells_without_a_partner_count_too(self, folder: Path) -> None:
        """A cut wire leaves a net in two pieces, and the cells at both ends differ."""
        cells = _masks()
        _cut_wire(cells)
        write_structures(folder / "small.gds", cells)
        assert _compare(folder).returncode == 1
        report = (folder / REPORT).read_text(encoding="utf-8").splitlines()
        named = [line for line in report if line.startswith("difference ")]
        assert [line for line in named if line.startswith("difference net ") and "MID" in line]
        assert report[0] == f"differences {len(named) + 2}"

    @pytest.mark.parametrize("first", ["cells", "design"])
    def test_a_name_inside_a_cell_stays(self, folder: Path, first: str) -> None:
        """Only the design has each name once, wherever it stands in the file."""
        cells = _masks()
        cells["HOLD"].labels.append(Label(NAMES, (500, 700), "en"))
        if first == "design":
            cells = {"small": cells.pop("small"), **cells}
        write_structures(folder / "small.gds", cells)
        deck = DECK + 'puts "names #{labels(4, 1).count}"\ncompare\n'
        (folder / "circuits.lvs").write_text(deck, encoding="utf-8")
        done = _compare(folder)
        assert done.returncode == 0, done.stdout + done.stderr
        assert "names 5\n" in done.stdout

    def test_the_deck_alone_misses_a_port_in_two_pieces(self, folder: Path) -> None:
        """It joins nets of the same name, so the script gives it each name once."""
        cells = _masks()
        _cut_port(cells)
        cells["HOLD"] = _switch((1, 0))
        write_structures(folder / "small.gds", cells)
        assert _compare(folder).returncode == 1
        write_structures(folder / "small.gds", {**cells, "small": _masks()["small"]})
        assert _compare(folder).returncode == 0
        verdict = folder / "verdict.lvs"
        verdict.write_text(DECK + "exit!(compare ? 0 : 5)\n", encoding="utf-8")
        (folder / "plain.cir").write_text(PLAIN, encoding="utf-8")
        write_structures(folder / "small.gds", cells)
        settings = {
            "masks": "small.gds",
            "netlist": "plain.cir",
            "result": "plain.lvsdb",
            "cell": "small",
            "cores": "1",
            "substrate": "GND",
        }
        words = [word for one in settings.items() for word in ("-rd", "=".join(one))]
        alone = subprocess.run(["klayout", "-b", "-r", str(verdict), *words], cwd=folder)
        assert alone.returncode == 0

    @pytest.mark.parametrize("asked", ["3", "max", None])
    def test_the_threads_can_be_limited(self, folder: Path, asked: str | None) -> None:
        """Without a limit, or with ``max`` as for the router, all processors are used."""
        used = asked if asked == "3" else str(os.cpu_count())
        done = _compare(folder, RULES, **({"THREADS": asked} if asked else {}))
        assert done.returncode == 0, done.stdout + done.stderr
        assert f"threads {used}\n" in done.stdout

    def test_a_deck_may_lack_threads_and_ground(self, folder: Path) -> None:
        """Such a deck gets neither variable."""
        deck = DECK.replace("threads #{$cores}", "own ground").replace("$substrate", '"GND"')
        deck = deck.replace("threads($cores.to_i)", "raise if $cores || $substrate")
        (folder / "circuits.lvs").write_text(deck + "compare\n", encoding="utf-8")
        done = _compare(folder, replace(RULES, threads_setting="", ground_setting=""))
        assert done.returncode == 0, done.stdout + done.stderr


@needs_klayout
class TestNoComparison:
    """A comparison that did not happen, or not whole, does not look like a match."""

    def _deck(self, folder: Path, ending: str) -> None:
        """Write the deck with another ending."""
        (folder / "circuits.lvs").write_text(DECK + ending, encoding="utf-8")

    def test_the_deck_ends_with_an_error(self, folder: Path) -> None:
        """An error before the comparison leaves no result."""
        self._deck(folder, 'raise "out of licences"\n')
        _refused(folder, _compare(folder), "the comparison deck ended with 1 and wrote no result")

    def test_the_deck_ends_with_an_error_after_a_match(self, folder: Path) -> None:
        """The result alone does not count."""
        self._deck(folder, "compare\nat_exit { exit!(3) }\n")
        _refused(
            folder,
            _compare(folder),
            "the comparison deck ended with 3, although it states no difference",
        )

    def test_the_deck_does_not_compare(self, folder: Path) -> None:
        """Finding both circuits is not yet a comparison."""
        self._deck(folder, "")
        _refused(folder, _compare(folder), "the comparison deck ended with 0 and wrote no result")

    def test_the_deck_writes_its_result_elsewhere(self, folder: Path) -> None:
        """The older result under the expected name is not read instead."""
        deck = replace(RULES, report_setting="o", settings=(("result", "other.lvsdb"),))
        done = _compare(folder, deck)
        _refused(folder, done, "the comparison deck ended with 0 and wrote no result")

    def test_the_deck_compares_another_cell(self, folder: Path) -> None:
        """A cell of the design may agree while the design does not."""
        (folder / "part.cir").write_text(PLAIN.partition(".SUBCKT small")[0], encoding="utf-8")
        deck = replace(
            RULES,
            top_setting="unused",
            netlist_setting="unread",
            settings=(("cell", "SWITCH"), ("netlist", str(folder / "part.cir"))),
        )
        done = _compare(folder, deck)
        _refused(folder, done, "the comparison deck did not compare the circuit small")

    def test_the_deck_dissolves_cells(self, folder: Path) -> None:
        """The number of compared cells is that of the netlist."""
        self._deck(
            folder, 'netlist.flatten_circuit("HOLD")\nschematic.flatten_circuit("HOLD")\ncompare\n'
        )
        _refused(folder, _compare(folder), "the deck compared 2 of 3 cells and 4 of 4 ports")

    def test_the_deck_drops_a_port(self, folder: Path) -> None:
        """A port that no cell uses is still one of the netlist."""
        cells = _masks()
        cells["small"].shapes.append(rectangle(WIRE, (0, 2000, 500, 2300)))
        cells["small"].labels.append(Label(NAMES, (100, 2100), "spare"))
        write_structures(folder / "small.gds", cells)
        text = NETLIST.replace("out en GND\n", "out en GND spare\n", 1)
        (folder / "small_final.cdl").write_text(text, encoding="utf-8")
        self._deck(folder, "schematic.purge\ncompare\n")
        _refused(folder, _compare(folder), "the deck compared 3 of 3 cells and 4 of 5 ports")

    def test_the_result_is_cut_off(self, folder: Path) -> None:
        """Only a result that can be read to its end counts."""
        self._deck(folder, "compare\nat_exit { File.truncate($result, 500) }\n")
        _refused(folder, _compare(folder), "the result of the comparison deck cannot be read")

    def test_the_masks_lack_the_design(self, folder: Path) -> None:
        """The deck finds no cell of this name."""
        cells = _masks()
        write_structures(folder / "small.gds", {"other": cells.pop("small"), **cells})
        _refused(folder, _compare(folder), "the comparison deck ended with 1 and wrote no result")


@pytest.mark.parametrize("name", ["small.gds", "small_final.cdl", "circuits.lvs", "cells.spice"])
def test_an_absent_file_is_named(folder: Path, name: str) -> None:
    """The report of an older run does not stay behind as the result."""
    (folder / name).unlink()
    _refused(folder, _compare(folder), f"there is no file {folder / name}")


@pytest.mark.parametrize("kept", [0, 3, 30, -4])
def test_masks_that_are_cut_off_are_refused(folder: Path, kept: int) -> None:
    """The end of the file is part of it."""
    masks = folder / "small.gds"
    masks.write_bytes(masks.read_bytes()[:kept])
    _refused(folder, _compare(folder), "small.gds is not a GDSII file, or it is cut off")


def test_masks_with_a_last_record_that_is_too_short_are_refused(folder: Path) -> None:
    """The file ends inside the record that would end it."""
    masks = folder / "small.gds"
    whole = masks.read_bytes()
    assert whole.endswith(b"\0\x04\x04\0")
    masks.write_bytes(whole[:-4] + b"\0\x08\x04\0")
    _refused(folder, _compare(folder), "small.gds is not a GDSII file, or it is cut off")


@pytest.mark.parametrize(
    ("old", "new", "reason"),
    [
        ("small in", "large in", "small_final.cdl holds no circuit small"),
        (".ENDS small\n", "", "small_final.cdl ends inside a circuit"),
        ("en GND SWITCH\nX2", "en GND switch\nX2", "the cell library holds no circuit switch"),
        ("X3 GND FILL", "M3 en en GND GND fet", "the cell library holds no circuit fet"),
        ("X3 GND FILL", "R3 GND FILL", "the cell library holds no circuit FILL"),
        ("in[0] mid en GND", "in[0] mid en", "X0 has 3 nets for 4 ports of SWITCH"),
        ("X1 mid", "X1 EN", "the deck would take these nets of small for one: en and EN"),
        ("out en GND\n", "out en GND OUT\n", "the deck would take these nets of small for one:"),
        (".ENDS small\n", ".ENDS\n.SUBCKT small in\n.ENDS\n", "small_final.cdl describes the"),
    ],
)
def test_a_netlist_that_cannot_be_compared(folder: Path, old: str, new: str, reason: str) -> None:
    """The deck would skip or join what the script refuses."""
    assert NETLIST.count(old) == 1
    (folder / "small_final.cdl").write_text(NETLIST.replace(old, new), encoding="utf-8")
    done = _compare(folder)
    _refused(folder, done, reason if reason.startswith(("the", "X")) else str(folder / reason))


@pytest.mark.parametrize(
    ("old", "new", "reason"),
    [
        ("B GND fet ", "B GND valve ", "the process does not describe the device valve of the"),
        ("l=200000u", "l=200000u m=2", "the process does not describe m of the device fet"),
        ("w=400000u", "w=400000x", "the cell SWITCH holds the number 400000x"),
        ("w=400000u", "w=width", "the cell SWITCH holds the number width"),
        ("w=400000u", "w=", "the cell SWITCH holds the number "),
        ("X0 A G B GND fet", "X0 A a B GND fet", "the deck would take these nets of SWITCH for"),
        (".subckt HOLD", ".subckt SWITCH", "describes the circuit SWITCH twice"),
    ],
)
def test_a_cell_that_cannot_be_compared(folder: Path, old: str, new: str, reason: str) -> None:
    """A device or a size without a meaning for the deck is not passed on."""
    assert CELLS.count(old) == 1
    (folder / "cells.spice").write_text(CELLS.replace(old, new), encoding="utf-8")
    prefix = "" if reason.startswith("the") else f"{folder / 'cells.spice'} "
    _refused(folder, _compare(folder), prefix + reason)


def test_a_netlist_of_fill_cells_is_refused(folder: Path) -> None:
    """Nothing would be left to compare."""
    text = ".SUBCKT small in[0] out en GND\nX3 GND FILL\nX4 out GND PROTECT\n.ENDS\n"
    (folder / "small_final.cdl").write_text(text, encoding="utf-8")
    done = _compare(folder)
    reason = f"{folder / 'small_final.cdl'} names no cell that the deck could compare"
    _refused(folder, done, reason)


def test_an_absent_klayout_is_named(folder: Path) -> None:
    """Without the tool there is no result."""
    tools = folder / "tools"
    tools.mkdir()
    for name in ("bash", "mktemp", "rm", "cat", "python3"):
        found = shutil.which(name)
        assert found
        (tools / name).symlink_to(found)
    _refused(folder, _compare(folder, PATH=str(tools)), "klayout is not installed")


def test_the_script_does_not_depend_on_the_order_of_unseen_models() -> None:
    """Write the models that the deck does not find in order, so that one deck gives one text."""
    scripts = [
        SignoffGenerator.generate_lvs_script(
            _process(replace(RULES, unseen=unseen)), DesignParams(top_module="small")
        )
        for unseen in (("tie", "clamp", "well"), ("well", "tie", "clamp"))
    ]

    assert scripts[0] == scripts[1]
    assert "\nUNSEEN = ['clamp', 'tie', 'well']\n" in scripts[0]


@pytest.mark.parametrize("process", [PDKType.TSMC28, PDKType.INTEL16, PDKType.CUSTOM])
def test_a_process_without_a_deck_is_refused(tmp_path: Path, process: PDKType) -> None:
    """A script that does nothing must not end like one that found no difference."""
    script = SignoffGenerator.generate_lvs_script(PDKConfig.from_pdk_type(process), DesignParams())
    done = subprocess.run(["bash", "-c", script], cwd=tmp_path, capture_output=True, text=True)
    assert done.returncode == 1
    assert done.stderr == (
        f"error: the process {process.value} states no comparison deck;"
        " compare the circuits with the tools of its vendor\n"
    )


def test_layout_rules_without_a_deck_are_refused(folder: Path) -> None:
    """A process may be laid out here and be compared elsewhere."""
    done = _compare(folder, None)
    assert done.returncode == 1
    assert "the process custom states no comparison deck" in done.stderr
