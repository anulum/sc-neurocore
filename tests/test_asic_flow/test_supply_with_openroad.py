# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the supply grid analysis with OpenROAD and the open processes

"""Measure the supply of every cell in a routed layout, and find each way it can be missing.

The tests need Yosys, OpenROAD and OpenSTA, and the process files below ``PDK_ROOT``. The
faults are made with OpenROAD in a copy of the routed layout.
"""

from __future__ import annotations

import csv
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from sc_neurocore.asic_flow.asic_flow import IRDropGenerator
from tests.test_asic_flow.layout_support import Layout
from tools.host_limits import time_limit

REPORT = "ir_drop_bank.txt"


def _openroad(folder: Path, name: str, script: str) -> subprocess.CompletedProcess[str]:
    """Run one script in OpenROAD."""
    (folder / name).write_text(script, encoding="utf-8")
    return subprocess.run(
        ["openroad", "-exit", name],
        cwd=folder,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=time_limit(300),
    )


def _analyse(
    layout: Layout, folder: Path, toggle_rate: float = 0.1, minimum_supply_v: float | None = None
) -> subprocess.CompletedProcess[str]:
    """Analyse the results of the layout step in ``folder``."""
    script = IRDropGenerator.generate(layout.pdk, layout.case.design, toggle_rate, minimum_supply_v)
    return _openroad(folder, "ir_drop.tcl", script)


def _values(folder: Path) -> dict[str, float]:
    """Return the summary that the analysis wrote."""
    lines = (folder / REPORT).read_text(encoding="utf-8").splitlines()
    return {name: float(value) for name, value in (line.split() for line in lines)}


def _copy(layout: Layout, folder: Path, change: str = "") -> Path:
    """Copy the results that the analysis reads, after a change to the routed design."""
    for name in ("constraints.sdc", "bank_final.def", "bank_final.spef"):
        shutil.copy(layout.folder / name, folder)
    if change:
        database = layout.folder / "bank_final.odb"
        script = f"read_db {database}\n{change}\nwrite_def bank_final.def\nputs changed\n"
        ended = _openroad(folder, "change.tcl", script)
        assert ended.stdout.rstrip().endswith("changed"), ended.stdout + ended.stderr
    return folder


def test_every_cell_of_the_layout_gets_its_voltage(layout: Layout, tmp_path: Path) -> None:
    """Pass with a value for each placed cell, the lowest as the two tables give it."""
    folder = _copy(layout, tmp_path)

    ended = _analyse(layout, folder)

    assert ended.returncode == 0, ended.stdout[-2000:] + ended.stderr
    placed = re.search(r"^COMPONENTS (\d+)", (folder / "bank_final.def").read_text(), re.MULTILINE)
    assert placed is not None
    values = _values(folder)
    assert values["cells"] == int(placed[1])
    assert values["cells_without_voltage"] == values["cells_below_limit"] == 0
    tables = {}
    for net in ("VDD", "VSS"):
        with open(folder / f"ir_drop_{net}_bank.csv", newline="", encoding="utf-8") as table:
            tables[net] = {row["Instance"]: float(row["Voltage"]) for row in csv.DictReader(table)}
    # The grid starts at the voltage of the process and at zero
    assert max(tables["VDD"].values()) == layout.pdk.voltage_v
    assert min(tables["VSS"].values()) == 0
    lowest = min(tables["VDD"][cell] - tables["VSS"][cell] for cell in tables["VDD"])
    assert values["lowest_cell_voltage_v"] == pytest.approx(lowest, abs=1e-6)
    assert values["required_cell_voltage_v"] < lowest < layout.pdk.voltage_v


def test_a_busier_design_gets_less_voltage(layout: Layout, tmp_path: Path) -> None:
    """Take the currents from the activity of the inputs."""
    lowest = []
    for toggle_rate in (0.0, 0.1, 0.5):
        assert _analyse(layout, _copy(layout, tmp_path), toggle_rate).returncode == 0
        lowest.append(_values(tmp_path)["lowest_cell_voltage_v"])

    assert lowest == sorted(lowest, reverse=True)
    assert len(set(lowest)) == 3


def test_wires_with_more_load_leave_less_voltage(layout: Layout, tmp_path: Path) -> None:
    """Take the currents from the wires that the layout step extracted."""
    folder = _copy(layout, tmp_path)
    assert _analyse(layout, folder).returncode == 0
    as_routed = _values(folder)["lowest_cell_voltage_v"]
    wires = folder / "bank_final.spef"
    heavier = wires.read_text(encoding="utf-8").replace("*C_UNIT 1 PF", "*C_UNIT 20 PF")
    assert "*C_UNIT 20 PF" in heavier
    wires.write_text(heavier, encoding="utf-8")

    assert _analyse(layout, folder).returncode == 0
    assert _values(folder)["lowest_cell_voltage_v"] < as_routed


def test_a_cell_below_the_limit_is_an_error(layout: Layout, tmp_path: Path) -> None:
    """Count the cells that get less than asked for, and name the weakest."""
    ended = _analyse(layout, _copy(layout, tmp_path), minimum_supply_v=layout.pdk.voltage_v)

    values = _values(tmp_path)
    assert ended.returncode == 1
    assert 0 < values["cells_below_limit"] <= values["cells"]
    assert f"{values['cells_below_limit']:.0f} have too little" in ended.stdout
    assert re.search(r"^the lowest is [\d.]+ V at \S+$", ended.stdout, re.MULTILINE)


def test_a_cell_without_a_supply_pin_connection_is_an_error(layout: Layout, tmp_path: Path) -> None:
    """Miss the one cell whose ground pin is not connected, although the grid is whole."""
    rules = layout.pdk.physical_rules
    assert rules is not None
    change = f"""\
foreach cell [[ord::get_db_block] getInsts] {{
    if {{[string match *_dff* [[$cell getMaster] getName]]}} {{ break }}
}}
[$cell findITerm {rules.ground_pins[0]}] disconnect"""

    ended = _analyse(layout, _copy(layout, tmp_path, change))

    values = _values(tmp_path)
    assert ended.returncode == 1
    assert (values["cells_without_voltage"], values["cells_below_limit"]) == (1, 0)
    assert "error: 1 of " in ended.stdout


@pytest.mark.parametrize("net", ["VDD", "VSS"])
def test_a_grid_with_loose_rails_is_an_error(layout: Layout, tmp_path: Path, net: str) -> None:
    """End before any voltage is reported, and leave no report of an earlier run."""
    change = f"""\
foreach wire [[[ord::get_db_block] findNet {net}] getSWires] {{
    foreach shape [$wire getWires] {{
        if {{[$shape isVia]}} {{ odb::dbSBox_destroy $shape }}
    }}
}}"""
    folder = _copy(layout, tmp_path, change)
    (folder / REPORT).write_text("an earlier run", encoding="utf-8")

    ended = _analyse(layout, folder)

    assert ended.returncode != 0
    assert "PSM-" in ended.stdout + ended.stderr
    assert not (folder / REPORT).exists()
