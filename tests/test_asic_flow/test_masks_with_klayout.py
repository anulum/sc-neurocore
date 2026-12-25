# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Masks of a small hand-made design, written by KLayout

"""Write the masks of a design whose every coordinate is known, and read them back."""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from sc_neurocore.asic_flow.asic_flow import (
    ClosedGap,
    DesignParams,
    GDSIIExporter,
    PDKConfig,
    PDKType,
)
from tests.test_asic_flow.gds_format import (
    Label,
    Masks,
    Placement,
    read_masks,
    write_masks,
)
from tools.host_limits import time_limit

needs_klayout = pytest.mark.skipif(not shutil.which("klayout"), reason="klayout not installed")

TECHNOLOGY = """\
VERSION 5.8 ;
UNITS
  DATABASE MICRONS 1000 ;
END UNITS
MANUFACTURINGGRID 0.005 ;
LAYER M1
  TYPE ROUTING ; DIRECTION HORIZONTAL ; PITCH 0.4 ; WIDTH 0.2 ;
END M1
LAYER V1
  TYPE CUT ;
END V1
LAYER M2
  TYPE ROUTING ; DIRECTION VERTICAL ; PITCH 0.4 ; WIDTH 0.2 ;
END M2
VIA step DEFAULT
  LAYER M1 ; RECT -0.15 -0.15 0.15 0.15 ;
  LAYER V1 ; RECT -0.05 -0.05 0.05 0.05 ;
  LAYER M2 ; RECT -0.15 -0.15 0.15 0.15 ;
END step
SITE core
  CLASS CORE ; SIZE 0.5 BY 2 ;
END core
END LIBRARY
"""
CELLS = """\
VERSION 5.8 ;
MACRO inv
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1 BY 2 ; SITE core ;
  PIN A
    DIRECTION INPUT ;
    PORT
      LAYER M1 ; RECT 0.2 0.9 0.4 1.1 ;
    END
  END A
END inv
MACRO nand
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.5 BY 2 ; SITE core ;
  PIN A
    DIRECTION INPUT ;
    PORT
      LAYER M1 ; RECT 0.2 0.9 0.4 1.1 ;
    END
  END A
END nand
END LIBRARY
"""
DESIGN = """\
VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN small ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 10000 8000 ) ;
COMPONENTS 3 ;
- u1 inv + PLACED ( 1000 2000 ) N ;
- u2 inv + PLACED ( 3000 4000 ) FS ;
- u3 nand + PLACED ( 6000 2000 ) N ;
END COMPONENTS
PINS 1 ;
- a + NET a + DIRECTION INPUT + USE SIGNAL
  + LAYER M2 ( -100 0 ) ( 100 500 ) + PLACED ( 5000 0 ) N ;
END PINS
SPECIALNETS 1 ;
- VDD + ROUTED M1 480 + SHAPE STRIPE ( 0 6000 ) ( 10000 6000 ) + USE POWER ;
END SPECIALNETS
NETS 1 ;
- a ( PIN a ) ( u1 A )
  + ROUTED M2 ( 5000 100 ) ( * 3000 ) step
    NEW M1 ( 1300 3000 ) ( 5000 * ) ;
END NETS
END DESIGN
"""
LAYER_MAP = """\
# layer   purposes   number and data type
M1    NET,VIA    11 0
M1    SPNET      11 3
V1    VIA        12 0
M2    NET,VIA    13 0
M2    PIN        13 2
NAME  M2/LABEL   13 5
DIEAREA ALL      99 0
"""
INVERTER = [((1, 0), (0, 0, 1000, 2000)), ((11, 0), (200, 900, 400, 1100))]
GATE = [((1, 0), (0, 0, 1500, 2000)), ((2, 0), (700, 100, 800, 1900))]


def _process(folder: Path) -> PDKConfig:
    """Write the files of the process and describe them."""
    (folder / "technology.lef").write_text(TECHNOLOGY, encoding="utf-8")
    (folder / "cells.lef").write_text(CELLS, encoding="utf-8")
    (folder / "layers.map").write_text(LAYER_MAP, encoding="utf-8")
    write_masks(folder / "cells.gds", {"inv": INVERTER, "nand": GATE, "unused": GATE})
    rules = PDKConfig.from_pdk_type(PDKType.SKY130).physical_rules
    assert rules is not None
    return PDKConfig(
        pdk_type=PDKType.CUSTOM,
        tech_lef="$PDK_ROOT/technology.lef",
        lef_file="$PDK_ROOT/cells.lef",
        physical_rules=replace(
            rules,
            cell_masks="$PDK_ROOT/cells.gds",
            layer_map="$PDK_ROOT/layers.map",
            closed_gaps=(),
        ),
    )


def _write(
    folder: Path, pdk: PDKConfig, top: str = "small", root: Path | None = None
) -> subprocess.CompletedProcess[str]:
    """Run the script in ``folder``, where an older file waits under the same name."""
    (folder / f"{top}.gds").write_bytes(b"of an older run")
    script = GDSIIExporter.generate(pdk, DesignParams(top_module=top))
    environment = {name: value for name, value in os.environ.items() if name != "PDK_ROOT"}
    if root is not None:
        environment["PDK_ROOT"] = str(root)
    return subprocess.run(
        ["bash", "-c", script],
        cwd=folder,
        env=environment,
        capture_output=True,
        text=True,
        timeout=time_limit(120),
    )


@pytest.fixture
def pdk(tmp_path: Path) -> PDKConfig:
    """Give the hand-made process and the routed design in one folder."""
    (tmp_path / "small_final.def").write_text(DESIGN, encoding="utf-8")
    return _process(tmp_path)


def _masks(folder: Path, pdk: PDKConfig) -> Masks:
    """Write the masks and read them back."""
    done = _write(folder, pdk, root=folder)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "small.gds: 2 kinds of cells, database unit 0.001 um" in done.stdout
    assert not (folder / "small.gds.partial").exists()
    return read_masks(folder / "small.gds")


def _boxes(masks: Masks, cell: str) -> set[tuple[tuple[int, int], tuple[int, int, int, int]]]:
    """Return layer and corners of every shape of a cell, wires with their width."""
    found = set()
    for shape in masks.structures[cell].shapes:
        points, half = list(shape.points), shape.width // 2
        if half:
            (x0, y0), (x1, y1) = points
            length = abs(x1 - x0) + abs(y1 - y0)
            right, up = (x1 - x0) // length, (y1 - y0) // length
            first, last = shape.ends
            x0, y0, x1, y1 = x0 - first * right, y0 - first * up, x1 + last * right, y1 + last * up
            points = [(x0 - half * up, y0 - half * right), (x1 + half * up, y1 + half * right)]
        across, along = zip(*points)
        found.add((shape.layer, (min(across), min(along), max(across), max(along))))
    return found


@needs_klayout
class TestMasks:
    """The file holds what the routed design states, at the stated places."""

    def test_every_cell_stands_where_the_design_places_it(
        self, tmp_path: Path, pdk: PDKConfig
    ) -> None:
        """A cell in a flipped row is mirrored about the x axis from its upper edge."""
        masks = _masks(tmp_path, pdk)
        assert masks.tops() == ["small"]
        placed = [
            one
            for one in masks.structures["small"].placements
            if one.name in {"inv", "nand", "unused"}
        ]
        assert sorted(placed, key=lambda one: one.origin) == [
            Placement("inv", (1000, 2000)),
            Placement("inv", (3000, 6000), mirrored=True),
            Placement("nand", (6000, 2000)),
        ]

    def test_a_cell_keeps_the_drawing_of_the_process(self, tmp_path: Path, pdk: PDKConfig) -> None:
        """Neither the outline of the LEF nor a cell that the design leaves out is added."""
        masks = _masks(tmp_path, pdk)
        assert _boxes(masks, "inv") == set(INVERTER)
        assert _boxes(masks, "nand") == set(GATE)
        assert "unused" not in masks.structures

    def test_wires_vias_and_ports_get_their_numbers(self, tmp_path: Path, pdk: PDKConfig) -> None:
        """A wire reaches half its width beyond its end points, a stripe does not."""
        masks = _masks(tmp_path, pdk)
        assert _boxes(masks, "small") == {
            ((99, 0), (0, 0, 10000, 8000)),
            ((11, 3), (0, 5760, 10000, 6240)),
            ((13, 0), (4900, 0, 5100, 3100)),
            ((11, 0), (1200, 2900, 5100, 3100)),
            ((13, 2), (4900, 0, 5100, 500)),
        }
        (via,) = [
            one for one in masks.structures["small"].placements if one.name not in {"inv", "nand"}
        ]
        assert via.origin == (5000, 3000)
        assert _boxes(masks, via.name) == {
            ((11, 0), (-150, -150, 150, 150)),
            ((12, 0), (-50, -50, 50, 50)),
            ((13, 0), (-150, -150, 150, 150)),
        }

    def test_a_port_is_named(self, tmp_path: Path, pdk: PDKConfig) -> None:
        """The name lies on the drawing of its port."""
        (label,) = _masks(tmp_path, pdk).structures["small"].labels
        assert label == Label((13, 5), label.origin, "a")
        assert 4900 <= label.origin[0] <= 5100 and 0 <= label.origin[1] <= 500

    def test_the_file_states_its_unit_and_no_date(self, tmp_path: Path, pdk: PDKConfig) -> None:
        """One database unit is a nanometre, and the same input gives the same bytes."""
        masks = _masks(tmp_path, pdk)
        assert masks.unit_in_user_units == pytest.approx(1e-3, rel=1e-12)
        assert masks.unit_in_metres == pytest.approx(1e-9, rel=1e-12)
        assert set(masks.dates) == {0}

    def test_the_unit_is_that_of_the_cells(self, tmp_path: Path, pdk: PDKConfig) -> None:
        """Wires and cells keep their size when a process draws in half nanometres."""
        fine = [
            (layer, (2 * left, 2 * low, 2 * right, 2 * high))
            for layer, (left, low, right, high) in INVERTER
        ]
        write_masks(tmp_path / "cells.gds", {"inv": fine, "nand": fine}, unit_um=0.0005)
        done = _write(tmp_path, pdk, root=tmp_path)
        assert done.returncode == 0, done.stdout + done.stderr
        masks = read_masks(tmp_path / "small.gds")
        assert masks.unit_in_metres == pytest.approx(5e-10, rel=1e-12)
        assert _boxes(masks, "inv") == set(fine)
        assert ((13, 0), (9800, 0, 10200, 6200)) in _boxes(masks, "small")

    def test_a_library_that_lies_beside_the_design_is_not_read(
        self, tmp_path: Path, pdk: PDKConfig
    ) -> None:
        """KLayout would read every LEF file of that folder, also one that nobody named."""
        (tmp_path / "older.lef").write_text("MACRO inv\n  SIZE wide BY high ;\nEND inv\n")
        assert _boxes(_masks(tmp_path, pdk), "inv") == set(INVERTER)

    def test_one_number_may_stand_for_every_purpose(self, tmp_path: Path, pdk: PDKConfig) -> None:
        """The layer map of some processes names the purpose ALL."""
        text = LAYER_MAP.replace("M1    NET,VIA    11 0\nM1    SPNET      11 3", "M1 ALL 11 0")
        (tmp_path / "layers.map").write_text(text, encoding="utf-8")
        assert ((11, 0), (0, 5760, 10000, 6240)) in _boxes(_masks(tmp_path, pdk), "small")

    def test_a_line_of_the_layer_map_may_end_with_a_comment(
        self, tmp_path: Path, pdk: PDKConfig
    ) -> None:
        """KLayout reads the entry before it."""
        text = LAYER_MAP.replace("M1    NET,VIA    11 0", "M1    NET,VIA    11 0  # wires")
        assert text != LAYER_MAP
        (tmp_path / "layers.map").write_text(text, encoding="utf-8")
        assert ((11, 0), (1200, 2900, 5100, 3100)) in _boxes(_masks(tmp_path, pdk), "small")


CUT, OTHER = (95, 20), (96, 20)


def _neighbours(folder: Path, pdk: PDKConfig, gap: int, *closed: ClosedGap) -> Masks:
    """Place ``nand`` against the right side of ``inv``, with a gap between shapes of both."""
    left, right = (600, 500, 940, 900), (gap - 60, 700, gap + 300, 1200)
    write_masks(
        folder / "cells.gds",
        {
            "inv": [*INVERTER, (CUT, left), (OTHER, left)],
            "nand": [*GATE, (CUT, right), (OTHER, right)],
        },
    )
    design = DESIGN.replace("( 6000 2000 ) N", "( 2000 2000 ) N")
    assert design != DESIGN
    (folder / "small_final.def").write_text(design, encoding="utf-8")
    assert pdk.physical_rules is not None
    rules = replace(pdk.physical_rules, closed_gaps=closed)
    return _masks(folder, replace(pdk, physical_rules=rules))


@needs_klayout
class TestClosedGaps:
    """Two cells side by side may leave less room than the process allows."""

    @pytest.mark.parametrize("gap", [5, 160, 265])
    def test_a_gap_below_the_limit_is_closed(
        self, tmp_path: Path, pdk: PDKConfig, gap: int
    ) -> None:
        """One piece fills the gap where both shapes face each other, and nothing else."""
        before = _neighbours(tmp_path, pdk, gap)
        after = _neighbours(tmp_path, pdk, gap, ClosedGap(CUT, 0.27))
        piece = (CUT, (1940, 2700, 1940 + gap, 2900))
        assert _boxes(after, "small") - _boxes(before, "small") == {piece}
        assert _boxes(before, "small") < _boxes(after, "small")
        for cell in ("inv", "nand"):
            assert after.structures[cell] == before.structures[cell]

    @pytest.mark.parametrize("gap", [270, 275, 400])
    def test_a_gap_that_the_process_allows_stays_open(
        self, tmp_path: Path, pdk: PDKConfig, gap: int
    ) -> None:
        """The limit itself is allowed."""
        before = _neighbours(tmp_path, pdk, gap)
        after = _neighbours(tmp_path, pdk, gap, ClosedGap(CUT, 0.27))
        assert after.structures == before.structures

    @pytest.mark.parametrize(("edge", "closed"), [(80, True), (135, False)])
    def test_a_gap_between_two_rows_counts_as_well(
        self, tmp_path: Path, pdk: PDKConfig, edge: int, closed: bool
    ) -> None:
        """The upper cell is mirrored, so both shapes are equally far from the common edge."""
        cut = (CUT, (100, 1500, 500, 2000 - edge))
        write_masks(tmp_path / "cells.gds", {"inv": [*INVERTER, cut], "nand": GATE})
        design = DESIGN.replace("( 3000 4000 ) FS", "( 1000 4000 ) FS")
        assert design != DESIGN
        (tmp_path / "small_final.def").write_text(design, encoding="utf-8")
        assert pdk.physical_rules is not None
        rules = replace(pdk.physical_rules, closed_gaps=(ClosedGap(CUT, 0.27),))
        masks = _masks(tmp_path, replace(pdk, physical_rules=rules))
        added = {box for layer, box in _boxes(masks, "small") if layer == CUT}
        assert added == ({(1100, 4000 - edge, 1500, 4000 + edge)} if closed else set())

    def test_shapes_that_face_each_other_only_across_a_corner_stay_apart(
        self, tmp_path: Path, pdk: PDKConfig
    ) -> None:
        """No rectangle joins them; the rules of the process refuse such masks."""
        cells = {"inv": [(CUT, (600, 500, 940, 900))], "nand": [(CUT, (60, 1000, 400, 1400))]}
        write_masks(tmp_path / "cells.gds", cells)
        design = DESIGN.replace("( 6000 2000 ) N", "( 2000 2000 ) N")
        (tmp_path / "small_final.def").write_text(design, encoding="utf-8")
        assert pdk.physical_rules is not None
        rules = replace(pdk.physical_rules, closed_gaps=(ClosedGap(CUT, 0.27),))
        masks = _masks(tmp_path, replace(pdk, physical_rules=rules))
        assert {layer for layer, _ in _boxes(masks, "small")}.isdisjoint({CUT})

    def test_every_layer_has_a_limit_of_its_own(self, tmp_path: Path, pdk: PDKConfig) -> None:
        """The same gap is closed on one layer and allowed on another."""
        limits = ClosedGap(CUT, 0.16), ClosedGap(OTHER, 0.2)
        added = _boxes(_neighbours(tmp_path, pdk, 160, *limits), "small")
        assert {layer for layer, _ in added} & {CUT, OTHER} == {OTHER}

    def test_the_limit_holds_in_the_unit_of_the_cells(self, tmp_path: Path, pdk: PDKConfig) -> None:
        """A process that draws in half nanometres states the same limit in micrometres."""
        fine = [(CUT, (0, 0, 800, 1000)), (CUT, (1330, 0, 2000, 1000))]
        wide = [(CUT, (0, 0, 800, 1000)), (CUT, (1340, 0, 2000, 1000))]
        write_masks(tmp_path / "cells.gds", {"inv": fine, "nand": wide}, unit_um=0.0005)
        assert pdk.physical_rules is not None
        rules = replace(pdk.physical_rules, closed_gaps=(ClosedGap(CUT, 0.27),))
        done = _write(tmp_path, replace(pdk, physical_rules=rules), root=tmp_path)
        assert done.returncode == 0, done.stdout + done.stderr
        assert "2 gaps below 0.27 um closed on layer 95/20\n" in done.stdout
        found = _boxes(read_masks(tmp_path / "small.gds"), "small")
        assert {box for layer, box in found if layer == CUT} == {
            (2800, 4000, 3330, 5000),
            (6800, 11000, 7330, 12000),
        }


@needs_klayout
class TestRefusals:
    """What would be missing from the masks is named, and no file is left."""

    @pytest.mark.parametrize(
        ("line", "lost"),
        [
            ("M1    NET,VIA    11 0", "M1/NET, M1/VIA"),
            ("M1    SPNET      11 3", "M1/SPNET"),
            ("V1    VIA        12 0", "V1/VIA"),
            ("M2    PIN        13 2", "M2/PIN"),
            ("NAME  M2/LABEL   13 5", "M2/LABEL"),
        ],
    )
    def test_a_layer_without_a_number(
        self, tmp_path: Path, pdk: PDKConfig, line: str, lost: str
    ) -> None:
        """KLayout would leave these shapes out with no more than a warning."""
        text = LAYER_MAP.replace(line, "")
        assert text != LAYER_MAP
        (tmp_path / "layers.map").write_text(text, encoding="utf-8")
        done = _write(tmp_path, pdk, root=tmp_path)
        assert done.returncode == 1
        assert f"error: the layer map has no entry for {lost}\n" in done.stderr
        assert not (tmp_path / "small.gds").exists()

    def test_a_number_for_some_vias_only(self, tmp_path: Path, pdk: PDKConfig) -> None:
        """KLayout leaves a via of another size out without even a warning."""
        text = LAYER_MAP.replace("V1    VIA  ", "V1    VIA:SIZE:0.3X0.3")
        assert text != LAYER_MAP
        (tmp_path / "layers.map").write_text(text, encoding="utf-8")
        done = _write(tmp_path, pdk, root=tmp_path)
        assert done.returncode == 1
        assert "error: the layer map has no entry for V1/VIA\n" in done.stderr
        assert not (tmp_path / "small.gds").exists()

    @pytest.mark.parametrize("library", [{"unused": GATE}, {"inv": [], "nand": []}])
    def test_a_cell_without_a_drawing(
        self,
        tmp_path: Path,
        pdk: PDKConfig,
        library: dict[str, list[tuple[tuple[int, int], tuple[int, int, int, int]]]],
    ) -> None:
        """An empty cell would look like a finished one, also when the library names it."""
        write_masks(tmp_path / "cells.gds", library)
        done = _write(tmp_path, pdk, root=tmp_path)
        assert done.returncode == 1
        assert "error: the cell masks hold no drawing of inv, nand\n" in done.stderr
        assert not (tmp_path / "small.gds").exists()

    @pytest.mark.parametrize(
        "name",
        ["small_final.def", "technology.lef", "cells.lef", "layers.map", "cells.gds"],
    )
    def test_an_absent_file(self, tmp_path: Path, pdk: PDKConfig, name: str) -> None:
        """The masks of an older run do not stay behind as the result."""
        (tmp_path / name).unlink()
        done = _write(tmp_path, pdk, root=tmp_path)
        assert done.returncode == 1
        assert f"error: there is no file {tmp_path / name}\n" in done.stderr
        assert not (tmp_path / "small.gds").exists()

    def test_an_unset_process_folder(self, tmp_path: Path, pdk: PDKConfig) -> None:
        """The path that cannot be completed is shown as it was written."""
        done = _write(tmp_path, pdk)
        assert done.returncode == 1
        assert "$PDK_ROOT/layers.map" in done.stderr
        assert not (tmp_path / "small.gds").exists()

    def test_a_design_of_another_name(self, tmp_path: Path, pdk: PDKConfig) -> None:
        """The file must hold the top module that was asked for."""
        shutil.copy(tmp_path / "small_final.def", tmp_path / "large_final.def")
        done = _write(tmp_path, pdk, top="large", root=tmp_path)
        assert done.returncode == 1
        assert "error: the masks hold small instead of large alone\n" in done.stderr
        assert not (tmp_path / "large.gds").exists()


@pytest.mark.parametrize("process", [PDKType.TSMC28, PDKType.INTEL16, PDKType.CUSTOM])
def test_a_process_without_masks_is_refused(tmp_path: Path, process: PDKType) -> None:
    """A script that does nothing must not end like one that wrote the masks."""
    done = _write(tmp_path, PDKConfig.from_pdk_type(process))
    assert done.returncode == 1
    assert done.stderr == (
        f"error: the process {process.value} states no cell masks and layer map;"
        " write the masks with the tools of its vendor\n"
    )


@pytest.mark.parametrize(("cells", "layers"), [("", "layers.map"), ("cells.gds", "")])
def test_both_files_of_the_process_are_needed(tmp_path: Path, cells: str, layers: str) -> None:
    """One of the two alone gives no masks."""
    pdk = PDKConfig.from_pdk_type(PDKType.SKY130)
    assert pdk.physical_rules is not None
    rules = replace(pdk.physical_rules, cell_masks=cells, layer_map=layers)
    done = _write(tmp_path, replace(pdk, physical_rules=rules))
    assert done.returncode == 1
    assert "the process sky130 states no cell masks and layer map" in done.stderr
