# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of what the supply grid analysis cannot be asked for

"""Requests that the analysis cannot answer end with an error, and its report is judged.

``test_supply_with_openroad.py`` runs the analysis itself.
"""

from __future__ import annotations

import math
import shutil
import subprocess
from pathlib import Path

import pytest

from sc_neurocore.asic_flow.asic_flow import DesignParams, IRDropGenerator, PDKConfig, PDKType
from tools.host_limits import time_limit


def _refusal(folder: Path, script: str) -> str:
    """Return the only line that a script prints before it ends with an error."""
    path = folder / "script.tcl"
    path.write_text(script, encoding="utf-8")
    ended = subprocess.run(
        ["yosys", "-c", str(path)],
        cwd=folder,
        capture_output=True,
        text=True,
        timeout=time_limit(60),
    )
    assert ended.returncode == 1
    return ended.stderr.strip()


@pytest.mark.skipif(shutil.which("yosys") is None, reason="Yosys is required to run Tcl")
@pytest.mark.parametrize(
    ("nets", "named"),
    [([], "none"), (["VDD"], "VDD"), (["VDD", "VSS", "VDDA", "VSSA"], "VDD, VSS, VDDA, VSSA")],
)
def test_the_analysis_needs_one_pair_of_nets(tmp_path: Path, nets: list[str], named: str) -> None:
    """No net of the design is left out without a word."""
    script = IRDropGenerator.generate(
        PDKConfig.from_pdk_type(PDKType.SKY130), DesignParams(power_nets=nets)
    )

    assert _refusal(tmp_path, script) == (
        f"error: the analysis needs one supply and one ground; the design names {named}"
    )


@pytest.mark.skipif(shutil.which("yosys") is None, reason="Yosys is required to run Tcl")
def test_a_process_without_verified_libraries_needs_a_limit(tmp_path: Path) -> None:
    """Take no limit from another process, and accept one that is stated."""
    pdk = PDKConfig.from_pdk_type(PDKType.TSMC28)

    assert _refusal(tmp_path, IRDropGenerator.generate(pdk, DesignParams())) == (
        "error: the process tsmc28 has no verified libraries; state minimum_supply_v"
    )
    stated = IRDropGenerator.generate(pdk, DesignParams(), minimum_supply_v=0.72)
    assert "required_cell_voltage_v 0.72" in stated


@pytest.mark.skipif(shutil.which("yosys") is None, reason="Yosys is required to run Tcl")
def test_a_cell_counts_with_the_worst_of_its_pins(tmp_path: Path) -> None:
    """Take the lowest supply and the highest ground, and read a name with a comma whole."""
    script = IRDropGenerator.generate(
        PDKConfig.from_pdk_type(PDKType.SKY130), DesignParams(top_module="bank")
    )
    for net, voltages in (("VDD", (1.7, 1.6, 1.65)), ("VSS", (0.01, 0.03, 0.02))):
        rows = [f"ram,0,{net}{pin},met1,1.0,2.0,{volt}" for pin, volt in enumerate(voltages)]
        table = "\n".join(["Instance,Terminal,Layer,X location,Y location,Voltage", *rows, ""])
        (tmp_path / f"ir_drop_{net}_bank.csv").write_text(table, encoding="utf-8")
    reader = script[script.index("proc worst_voltages") : script.index("set cells 0")]

    assert _refusal(tmp_path, f"{reader}puts stderr [list $supplies $grounds]\nexit 1\n") == (
        "{ram,0 1.6} {ram,0 0.03}"
    )


@pytest.mark.parametrize("toggle_rate", [-0.1, float("nan"), float("inf")])
def test_a_toggle_rate_is_a_count(toggle_rate: float) -> None:
    """Refuse a rate that no input can have."""
    pdk = PDKConfig.from_pdk_type(PDKType.SKY130)

    with pytest.raises(ValueError, match="toggle_rate must be a finite number from 0"):
        IRDropGenerator.generate(pdk, DesignParams(), toggle_rate=toggle_rate)


MET = {
    "cells": "2099",
    "cells_without_voltage": "0",
    "cells_below_limit": "0",
    "lowest_cell_voltage_v": "1.799824",
    "required_cell_voltage_v": "1.6",
}


def _report(values: dict[str, str]) -> str:
    """Write one name and one number in each line, as the script does."""
    return "".join(f"{name} {number}\n" for name, number in values.items())


def test_a_report_with_every_cell_above_the_limit_passes() -> None:
    """Return the lowest voltage as the metric."""
    judged = IRDropGenerator.evaluate_report(_report(MET))

    assert (judged.check_name, judged.passed, judged.metric) == ("IR drop", True, 1.799824)
    assert judged.details == (
        "cells=2099 cells_without_voltage=0 cells_below_limit=0"
        " lowest_cell_voltage_v=1.79982 required_cell_voltage_v=1.6"
    )
    assert IRDropGenerator.evaluate_report(_report(MET | {"lowest_cell_voltage_v": "1.6"})).passed


@pytest.mark.parametrize(
    ("name", "number"),
    [
        ("cells", "0"),
        ("cells_without_voltage", "1"),
        ("cells_below_limit", "1"),
        ("lowest_cell_voltage_v", "1.599999"),
        ("required_cell_voltage_v", "1.8"),
        ("required_cell_voltage_v", "0"),
    ],
)
def test_each_value_can_fail_the_supply(name: str, number: str) -> None:
    """Refuse a report as soon as one of its values is not met."""
    assert not IRDropGenerator.evaluate_report(_report(MET | {name: number})).passed


@pytest.mark.parametrize("name", sorted(MET))
def test_a_report_without_one_number_does_not_pass(name: str) -> None:
    """Name the value that is missing, no number, not finite or stated twice."""
    without = {key: number for key, number in MET.items() if key != name}
    reports = [
        _report(without),
        _report(MET | {name: "nan"}),
        _report(MET | {name: "inf"}),
        _report(MET | {name: "none"}),
        _report(MET) + f"{name} {MET[name]}\n",
    ]

    for report in reports:
        judged = IRDropGenerator.evaluate_report(report)
        assert not judged.passed
        assert judged.details == f"the report states no value for {name}"
        assert math.isnan(judged.metric)
