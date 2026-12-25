# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of stated pin places with OpenROAD and the open processes

"""Put ports at stated places on the die and find them there in the routed layout.

The tests need Yosys, OpenROAD and OpenSTA, and the process files below ``PDK_ROOT``. The
places are read from the DEF file, not from what the script says about them.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path
from typing import NamedTuple

import pytest

from sc_neurocore.asic_flow.asic_flow import (
    ASICFlowGenerator,
    DesignParams,
    IOConstraintGenerator,
    IOPin,
    PDKType,
)
from tests.test_asic_flow.layout_support import BANK, Layout
from tools.host_limits import time_limit

PORTS = [
    "clk",
    "rst_n",
    "load",
    "one",
    "zero",
    *(f"{bus}[{bit}]" for bus in ("a", "q") for bit in range(8)),
]
ONLY_SKY130 = pytest.mark.parametrize("layout", [PDKType.SKY130], indirect=True, ids=["sky130"])


class Shape(NamedTuple):
    """One port in a DEF file, with lengths in micrometres."""

    direction: str
    layer: str
    left: float
    lower: float
    right: float
    upper: float


def _ports(path: Path) -> tuple[tuple[float, ...], dict[str, Shape]]:
    """Read the corners of the die and every signal port of a DEF file."""
    text = path.read_text(encoding="utf-8")
    units = re.search(r"UNITS DISTANCE MICRONS (\d+)", text)
    die = re.search(r"DIEAREA \( (\S+) (\S+) \) \( (\S+) (\S+) \)", text)
    assert units is not None and die is not None
    scale = int(units[1])
    section = text[text.index("\nPINS ") : text.index("\nEND PINS")]
    found = {}
    for entry in section.split("\n    - ")[1:]:
        if "USE POWER" in entry or "USE GROUND" in entry:
            continue
        fields = re.search(
            r"DIRECTION (\w+).*LAYER (\w+) \( (\S+) (\S+) \) \( (\S+) (\S+) \)"
            r"\s+\+ (?:FIXED|PLACED) \( (\S+) (\S+) \) N",
            entry,
            re.DOTALL,
        )
        assert fields is not None, entry
        x, y = int(fields[7]), int(fields[8])
        found[entry.split()[0]] = Shape(
            fields[1].lower(),
            fields[2],
            (x + int(fields[3])) / scale,
            (y + int(fields[4])) / scale,
            (x + int(fields[5])) / scale,
            (y + int(fields[6])) / scale,
        )
    return tuple(int(corner) / scale for corner in die.groups()), found


def _pitch(layout: Layout, layer: str) -> float:
    """Return the distance between two tracks as the DEF file states it, in micrometres."""
    text = (layout.folder / "bank_final.def").read_text(encoding="utf-8")
    steps = re.findall(rf"^TRACKS \w \S+ DO \d+ STEP (\d+) LAYER {layer} ;", text, re.MULTILINE)
    units = re.search(r"UNITS DISTANCE MICRONS (\d+)", text)
    assert units is not None and len(set(steps)) == 1
    return int(steps[0]) / int(units[1])


def _is_at(pin: IOPin, shape: Shape, die: tuple[float, ...], pitch: float) -> bool:
    """Say whether a port touches its side of the die, near its offset and on its layer."""
    left, lower, right, upper = die
    inside = left <= shape.left and lower <= shape.lower
    inside = inside and shape.right <= right and shape.upper <= upper
    touches = {
        "N": shape.upper == upper,
        "S": shape.lower == lower,
        "E": shape.right == right,
        "W": shape.left == left,
    }[pin.side]
    middle = (
        (shape.left + shape.right) / 2 - left
        if pin.side in "NS"
        else (shape.lower + shape.upper) / 2 - lower
    )
    near = abs(middle - pin.offset_um) <= pitch / 2 + 1e-6
    return inside and touches and near and shape.layer == pin.layer


def _flow(layout: Layout, folder: Path, design: DesignParams, pins: str) -> None:
    """Write the flow of ``bank`` beside its synthesised netlist, with stated places."""
    for name, text in ASICFlowGenerator().generate(layout.pdk, design).to_dict().items():
        (folder / name).write_text(text, encoding="utf-8")
    (folder / "bank.sv").write_text(BANK, encoding="utf-8")
    shutil.copy(layout.folder / "synth_bank.v", folder)
    (folder / "pins.tcl").write_text(pins, encoding="utf-8")


def _make(folder: Path, step: str) -> subprocess.CompletedProcess[str]:
    """Run the steps after the synthesis up to ``step``."""
    return subprocess.run(
        ["make", step, "THREADS=4", "-o", "synth"],
        cwd=folder,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=time_limit(1200),
    )


def _floorplan(
    layout: Layout, folder: Path, pins: list[IOPin], design: DesignParams | None = None
) -> tuple[tuple[float, ...], dict[str, Shape]]:
    """Run the floorplan step and read the ports from a DEF file."""
    design = design or layout.case.design
    _flow(layout, folder, design, IOConstraintGenerator.generate(pins, design))
    with open(folder / "floorplan.tcl", "a", encoding="utf-8") as script:
        script.write("write_def ports.def\n")
    ended = _make(folder, "floorplan")
    assert ended.returncode == 0, ended.stdout[-2000:]
    return _ports(folder / "ports.def")


def test_the_routed_design_keeps_the_stated_places(layout: Layout, tmp_path: Path) -> None:
    """Spread every port over the four sides, route the design and find each port there."""
    design = layout.case.design
    pins = IOConstraintGenerator.auto_assign(PORTS, design=design, pdk=layout.pdk)
    _flow(layout, tmp_path, design, IOConstraintGenerator.generate(pins, design))

    ended = _make(tmp_path, "sta")

    assert ended.returncode == 0, ended.stdout[-2000:]
    die, ports = _ports(tmp_path / "bank_final.def")
    assert sorted(ports) == sorted(PORTS)
    for pin in pins:
        assert _is_at(pin, ports[pin.name], die, _pitch(layout, pin.layer)), pin
    outputs = {name for name, shape in ports.items() if shape.direction == "output"}
    assert outputs == {"one", "zero", *(f"q[{bit}]" for bit in range(8))}
    report = (tmp_path / "pins_bank.txt").read_text(encoding="utf-8").splitlines()
    assert [line.split()[:3] for line in report] == [
        [pin.name, pin.side, pin.layer] for pin in pins
    ]


def test_an_offset_counts_from_the_corner_of_the_die(layout: Layout, tmp_path: Path) -> None:
    """Place one port on each side of a die away from the origin; the tool places the rest."""
    left, lower, right, upper = 20.0, 30.0, 140.0, 150.0
    design = replace(
        layout.case.design,
        die_area_um=(left, lower, right, upper),
        core_area_um=(left + 10, lower + 10, right - 10, upper - 10),
    )
    rules = layout.pdk.physical_rules
    assert rules is not None
    beside, across = rules.pin_layers
    pins = [
        IOPin("clk", "input", "N", 30.1, across),
        IOPin("rst_n", "input", "W", 50.3, beside),
        IOPin("q[3]", "output", "E", 70.2, beside),
        IOPin("a[3]", "", "S", 90.4, across),
    ]

    die, ports = _floorplan(layout, tmp_path, pins, design)

    assert die == (left, lower, right, upper)
    assert sorted(ports) == sorted(PORTS)
    for pin in pins:
        assert _is_at(pin, ports[pin.name], die, _pitch(layout, pin.layer)), pin


def _refused(layout: Layout, folder: Path, pins: str, *, height_um: float = 120.0) -> list[str]:
    """Run the floorplan step, which has to fail, and return what the script says."""
    design = replace(
        layout.case.design,
        die_area_um=(0, 0, 120, height_um),
        core_area_um=(10, 10, 110, height_um - 10),
    )
    _flow(layout, folder, design, pins)
    (folder / "pins_bank.txt").write_text("an earlier run", encoding="utf-8")
    ended = _make(folder, "floorplan")
    assert ended.returncode != 0
    assert not (folder / "bank_floorplan.odb").exists()
    assert not (folder / "pins_bank.txt").exists()
    lines = ended.stdout.splitlines()
    return [line for line in lines if line.startswith("error: ") or "PPL-0070" in line]


@ONLY_SKY130
@pytest.mark.parametrize(
    ("pins", "said"),
    [
        ([IOPin("sum", "", "N", 30, "met2")], "the design has no port sum"),
        (
            [IOPin("clk", "output", "N", 30, "met2")],
            "port clk is of type input, not output",
        ),
        (
            [IOPin("clk", "input", "N", 30, "Metal2")],
            "the process has no layer Metal2 for pin clk",
        ),
        (
            [IOPin("clk", "input", "N", 30, "met3")],
            "wires on met3 run along side N of pin clk",
        ),
        (
            [IOPin("clk", "input", "W", 30, "met2")],
            "wires on met2 run along side W of pin clk",
        ),
        (
            [IOPin("clk", "input", "E", 120.4, "met3")],
            "side E has no track on met3 at 120.4 um for pin clk",
        ),
        (
            [IOPin("a[0]", "", "S", 30, "met2"), IOPin("a[1]", "", "S", 30.2, "met2")],
            "pins a[0] and a[1] need the same track on side S",
        ),
    ],
)
def test_a_pin_without_a_place_stops_the_step(
    layout: Layout, tmp_path: Path, pins: list[IOPin], said: str
) -> None:
    """Say what is wrong before any pin is placed, the good ones included."""
    good = IOPin("rst_n", "input", "N", 80, "met2")
    script = IOConstraintGenerator.generate([good, *pins], layout.case.design)

    assert _refused(layout, tmp_path, script) == [f"error: {said}"]


@ONLY_SKY130
@pytest.mark.parametrize("edge_nm", [None, 0, 64000])
def test_a_side_with_too_many_pins_stops_the_step(
    layout: Layout, tmp_path: Path, edge_nm: int | None
) -> None:
    """State first how many pins the side can hold, then the pins that collide.

    A track on the edge of the die holds no pin, because half of the pin would lie outside.
    """
    pins = [IOPin(name, "", "E", 3 * i, "met5") for i, name in enumerate(PORTS)]
    script = IOConstraintGenerator.generate(pins, layout.case.design)
    if edge_nm is not None:
        layer = "[[ord::get_db_tech] findLayer met5]"
        grid = f"[[ord::get_db_block] findTrackGrid {layer}]"
        script = f"{grid} addGridPatternY {edge_nm} 1 3400\n{script}"

    first, *others = _refused(layout, tmp_path, script, height_um=64)

    assert first == "error: side E has 19 tracks on met5 for 21 pins"
    assert len(others) >= 2
    assert all(line.startswith("error: pins ") for line in others)


@ONLY_SKY130
def test_a_place_that_is_taken_stops_the_step(layout: Layout, tmp_path: Path) -> None:
    """Notice that the tool moved a pin away from another shape at its place."""
    pin = IOPin("clk", "input", "N", 30.13, "met2")
    before = "place_pin -pin_name load -layer met2 -location {30.13 120} -force_to_die_boundary\n"
    script = before + IOConstraintGenerator.generate([pin], layout.case.design)

    placed_before, placed, said = _refused(layout, tmp_path, script)

    assert "Pin load placed" in placed_before and "Pin clk placed" in placed
    assert said == "error: the place of pin clk on side N is not free"
