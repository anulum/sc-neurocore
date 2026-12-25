# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Masks of a routed design in the open processes

"""Write the masks of the routed small design and compare them with its DEF file."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import pytest

from sc_neurocore.asic_flow.asic_flow import PDKType, SignoffGenerator
from tests.test_asic_flow.gds_format import (
    Masks,
    Placement,
    Shape,
    Structure,
    rectangle,
    change_cell,
    read_masks,
)
from tests.test_asic_flow.layout_support import Layout
from tools.host_limits import time_limit

#: Number of the drawing and of the port names of each layer, from the layer lists of the
#: processes: sky130 "GDS layers" table, gf180mcu "Layer table".
_NUMBERS = {
    PDKType.SKY130: {
        "drawn": {(67, 20), (67, 44), *((layer, 20) for layer in range(68, 73))}
        | {(layer, 44) for layer in range(68, 72)},
        "ports": {(layer, 16) for layer in range(68, 73)},
        "names": {(layer, 5) for layer in range(68, 73)},
        "outline": {(235, 4)},
    },
    PDKType.GF180MCU: {
        "drawn": {(layer, 0) for layer in (34, 35, 36, 38, 40, 41, 42, 46, 81)},
        "ports": {(layer, 10) for layer in (34, 36, 42, 46, 81)},
        "names": {(layer, 10) for layer in (34, 36, 42, 46, 81)},
        "outline": {(0, 0)},
    },
}


def _section(text: str, name: str) -> list[str]:
    """Return the entries of one section of a DEF file."""
    found = re.search(rf"^{name} (\d+) ;$(.*?)^END {name}$", text, re.MULTILINE | re.DOTALL)
    assert found, name
    entries = [entry.strip() for entry in re.split(r"^\s*- ", found[2], flags=re.MULTILINE)[1:]]
    assert len(entries) == int(found[1])
    return entries


@pytest.fixture(scope="module")
def masks(layout: Layout) -> Masks:
    """Read the masks that the run wrote."""
    return read_masks(layout.folder / "bank.gds")


@pytest.fixture(scope="module")
def routed(layout: Layout) -> str:
    """Return the DEF file of the layout."""
    return (layout.folder / "bank_final.def").read_text(encoding="utf-8")


def _grid(routed: str) -> int:
    """Return how many steps of the DEF file make one nanometre."""
    found = re.search(r"^UNITS DISTANCE MICRONS (\d+) ;$", routed, re.MULTILINE)
    assert found
    return int(found[1]) // 1000


def _top(masks: Masks) -> Structure:
    """Return the only cell that no other one holds."""
    assert masks.tops() == ["bank"]
    assert masks.unit_in_metres == pytest.approx(1e-9, rel=1e-12)
    return masks.structures["bank"]


def test_every_cell_of_the_design_is_drawn_once(layout: Layout, masks: Masks, routed: str) -> None:
    """Each kind of cell is placed as often as the DEF file places it, at the same points."""
    grid, prefix = _grid(routed), layout.pdk.cell_prefix
    asked: Counter[str] = Counter()
    upright = set()
    for entry in _section(routed, "COMPONENTS"):
        kind = entry.split()[1]
        asked[kind] += 1
        place = re.search(r"\+ (?:PLACED|FIXED) \( (\d+) (\d+) \) N ;$", entry)
        if place:
            upright.add((kind, (int(place[1]) // grid, int(place[2]) // grid)))
    placed = [one for one in _top(masks).placements if one.name.startswith(prefix)]
    assert Counter(one.name for one in placed) == asked
    assert upright == {
        (one.name, one.origin) for one in placed if not one.mirrored and one.angle == 0.0
    }


def test_a_cell_is_drawn_as_in_the_process(layout: Layout, masks: Masks) -> None:
    """Every used cell holds the shapes and names of the library, none is empty."""
    rules = layout.pdk.with_pdk_root(os.environ["PDK_ROOT"]).physical_rules
    assert rules is not None
    library = read_masks(Path(rules.cell_masks)).structures
    used = {one.name for one in _top(masks).placements} & library.keys()
    assert len(used) > 20
    for name in used:
        drawn = masks.structures[name]
        assert drawn.shapes, name
        assert Counter(one.normalised() for one in drawn.shapes) == Counter(
            one.normalised() for one in library[name].shapes
        ), name
        assert set(drawn.labels) == set(library[name].labels), name


def test_every_shape_has_a_number_of_the_process(layout: Layout, masks: Masks) -> None:
    """Wires, vias, ports and names use the numbers of the process and no others."""
    numbers = _NUMBERS[layout.pdk.pdk_type]
    top = _top(masks)
    vias = [one.name for one in top.placements if not one.name.startswith(layout.pdk.cell_prefix)]
    drawn = {shape.layer for shape in top.shapes}
    drawn |= {shape.layer for name in vias for shape in masks.structures[name].shapes}
    allowed = numbers["drawn"] | numbers["ports"] | numbers["outline"]
    assert drawn <= allowed
    assert len(drawn & numbers["drawn"]) >= 8
    assert numbers["outline"] <= drawn
    assert {label.layer for label in top.labels} <= numbers["names"]


def test_every_port_is_named_on_its_own_shape(layout: Layout, masks: Masks, routed: str) -> None:
    """The name of a port lies inside a rectangle that the DEF file gives to it."""
    grid = _grid(routed)
    shapes: dict[str, list[tuple[int, int, int, int]]] = {}
    for entry in _section(routed, "PINS"):
        name = entry.split()[0]
        place = re.search(r"\+ (?:PLACED|FIXED) \( (-?\d+) (-?\d+) \) N", entry)
        assert place, entry
        x, y = int(place[1]), int(place[2])
        for box in re.findall(r"\+ LAYER \S+ \( (-?\d+) (-?\d+) \) \( (-?\d+) (-?\d+) \)", entry):
            left, low, right, high = (int(edge) for edge in box)
            corners = (left + x, low + y, right + x, high + y)
            shapes.setdefault(name, []).append(
                (corners[0] // grid, corners[1] // grid, corners[2] // grid, corners[3] // grid)
            )
    labels = _top(masks).labels
    assert {label.text for label in labels} == shapes.keys()
    for label in labels:
        x, y = label.origin
        assert any(
            left <= x <= right and low <= y <= high for left, low, right, high in shapes[label.text]
        ), label


def test_the_masks_keep_the_rules_of_the_process(layout: Layout) -> None:
    """The whole deck ran on these masks and found nothing, its report says how much."""
    report = (layout.folder / "drc_bank.txt").read_text(encoding="utf-8")
    verdict = SignoffGenerator.evaluate_drc_report(report)
    assert verdict.passed, verdict.details
    assert int(report.split()[1]) > 200
    digest = hashlib.sha256((layout.folder / "bank.gds").read_bytes()).hexdigest()
    assert f"masks_sha256 {digest}\n" in report


def test_the_masks_hold_the_circuit_of_the_netlist(layout: Layout) -> None:
    """The comparison deck of the process finds the whole design and no difference."""
    report = (layout.folder / "lvs_bank.txt").read_text(encoding="utf-8")
    verdict = SignoffGenerator.evaluate_lvs_report(report)
    assert verdict.passed, verdict.details
    counts = dict(line.split()[:2] for line in report.splitlines())
    assert int(counts["ports_compared"]) == 1 + 1 + 1 + 8 + 8 + 2 + 2
    assert int(counts["circuits_compared"]) > 20
    netlist = (layout.folder / "bank_final.cdl").read_text(encoding="utf-8")
    placed = Counter(re.findall(rf"\b{layout.pdk.cell_prefix}\w+$", netlist, re.MULTILINE))
    left_out = {
        words[1]: int(words[2])
        for words in map(str.split, report.splitlines())
        if words[0] == "not_compared"
    }
    assert left_out.items() <= placed.items()
    assert int(counts["cells_compared"]) == placed.total() - sum(left_out.values())
    for name, file in (("masks", "bank.gds"), ("netlist", "bank_final.cdl")):
        digest = hashlib.sha256((layout.folder / file).read_bytes()).hexdigest()
        assert f"{name}_sha256 {digest}\n" in report


_Fault = Callable[[Structure], tuple[Placement | None, list[Shape]]]


def _short(design: Structure) -> tuple[Placement | None, list[Shape]]:
    """Draw a wire from one input to the next one."""
    first, second = (
        next(one for one in design.labels if one.text == name) for name in ("a[0]", "a[1]")
    )
    (left, low), (right, high) = sorted((first.origin, second.origin))
    layer = next(
        one.layer
        for one in design.shapes
        if one.layer[0] == first.layer[0] and one.layer[1] in (0, 20)
    )
    low, high = sorted((low, high))
    return None, [rectangle(layer, (left - 70, low - 70, right + 70, high + 70))]


def _open(design: Structure) -> tuple[Placement | None, list[Shape]]:
    """Leave the via out that is nearest to an input."""
    x, y = next(one.origin for one in design.labels if one.text == "load")
    vias = [one for one in design.placements if one.name.startswith("VIA")]
    return min(vias, key=lambda via: abs(via.origin[0] - x) + abs(via.origin[1] - y)), []


def _absent(design: Structure) -> tuple[Placement | None, list[Shape]]:
    """Leave one gate out."""
    return next(one for one in design.placements if "nand2_1" in one.name), []


@pytest.mark.parametrize("fault", [_short, _open, _absent])
def test_a_fault_in_the_masks_of_the_process_is_found(
    layout: Layout, tmp_path: Path, fault: _Fault
) -> None:
    """One drawn or missing element is enough for the comparison to fail."""
    for name in ("bank.gds", "bank_final.cdl", "lvs_check.sh"):
        shutil.copy(layout.folder / name, tmp_path)
    drop, add = fault(read_masks(tmp_path / "bank.gds").structures["bank"])
    change_cell(tmp_path / "bank.gds", "bank", drop=drop, add=add)
    done = subprocess.run(
        ["bash", "lvs_check.sh"],
        cwd=tmp_path,
        env={**os.environ, "THREADS": "4"},
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=time_limit(1800),
    )
    assert done.returncode == 1, done.stdout
    assert "error: the masks and the netlist differ" in done.stderr
    report = (tmp_path / "lvs_bank.txt").read_text(encoding="utf-8")
    verdict = SignoffGenerator.evaluate_lvs_report(report)
    assert not verdict.passed and verdict.metric > 0.0
