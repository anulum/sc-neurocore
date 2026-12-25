# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the recorded runs of the ASIC flow

"""The recorded runs with the real tools are evidence for the scripts of today.

``tests/fixtures/asic_flow_runs`` holds one run for each open process: the neuron from its
source to the checked masks, with Yosys, OpenROAD, OpenSTA and KLayout. No tool is needed
here. The scripts are generated again and compared with those that ran, and the results are
judged by the function that judges a run. The recorder itself runs in
``tests/test_asic_flow/test_layout_with_openroad.py`` where the tools are installed.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from tools.asic_flow_record import CASES, RECORDS, REPOSITORY, SCRIPTS, check, main, problems
from tools.host_limits import time_limit

CASE_NAMES = pytest.mark.parametrize("name", sorted(CASES))


def _record(name: str) -> dict[str, Any]:
    """Return a stored record that a test may change."""
    text = (REPOSITORY / RECORDS / f"{name}.json").read_text(encoding="utf-8")
    record: dict[str, Any] = json.loads(text)
    return record


@CASE_NAMES
def test_a_stored_run_used_the_scripts_of_today(name: str) -> None:
    """Accept the record, which names each tool and each file of the process."""
    record = _record(name)

    assert problems(record, CASES[name]) == []
    assert sorted(record["scripts"]) == sorted(SCRIPTS)
    assert sorted(record["tools"]) == ["klayout", "openroad", "sta", "yosys"]
    assert all(record["tools"].values())
    kinds = [Path(path).suffix for path in record["process_files"] if "openrcx" not in path]
    assert sorted(kinds) == [".drc", ".gds", ".lef", ".lib", ".lvs", ".map", ".spice", ".tlef"]
    assert any("openrcx" in path for path in record["process_files"])
    rules = "\n".join(record["rules_report"])
    assert re.search(r"^rules_checked [2-9]\d\d$", rules, re.MULTILINE)
    assert re.search(r"^masks_sha256 [0-9a-f]{64}$", rules, re.MULTILINE)
    assert re.search(r"^left_out how much of the chip ", rules, re.MULTILINE)


@CASE_NAMES
def test_a_script_that_did_not_run_is_named(name: str) -> None:
    """Refuse a record that does not mention one of the steps."""
    record = _record(name)
    del record["scripts"]["lvs_check.sh"]

    assert problems(record, CASES[name]) == ["lvs_check.sh is not the script that ran"]


def _set(record: dict[str, Any], *place: str, value: object) -> None:
    """Replace one value of a record, which has to be there."""
    *path, last = place
    for step in path:
        record = record[step]
    assert last in record
    record[last] = value


@CASE_NAMES
@pytest.mark.parametrize(
    ("place", "value", "problem"),
    [
        (("schema",), "other", "the record does not follow sc-neurocore.asic-flow-run.v1"),
        (("process",), "ihp", "it ran in the process ihp"),
        (("source", "sha256"), "0" * 64, "hdl/sc_lif_neuron.v is not the source that ran"),
        (("source", "path"), "hdl/a.v", "hdl/sc_lif_neuron.v is not the source that ran"),
        *(
            (("scripts", script), "0" * 64, f"{script} is not the script that ran")
            for script in SCRIPTS
        ),
        (("broken_routing_rules",), 3, "the routing breaks 3 rules"),
    ],
)
def test_a_record_of_something_else_is_refused(
    name: str, place: tuple[str, ...], value: object, problem: str
) -> None:
    """Name exactly the part of the record that does not belong to the case."""
    record = _record(name)
    _set(record, *place, value=value)

    assert problems(record, CASES[name]) == [problem]


@pytest.mark.parametrize(
    ("value", "number"),
    [
        ("setup_worst_slack_ns", "-0.001"),
        ("hold_worst_slack_ns", "-0.001"),
        ("drivers_without_wires", "1"),
        ("unchecked_endpoints", "1"),
        ("limit_violations", "1"),
    ],
)
def test_a_run_that_missed_its_limits_is_no_evidence(value: str, number: str) -> None:
    """Judge the numbers of the report, not the fact that a run was recorded."""
    record = _record("sky130")
    report = [line for line in record["timing_report"] if not line.startswith(f"{value} ")]
    assert len(report) == len(record["timing_report"]) - 1
    record["timing_report"] = [*report, f"{value} {number}"]

    (problem,) = problems(record, CASES["sky130"])

    assert problem.startswith("the timing is not met: ")
    assert f"{value}={float(number):g}" in problem


def test_a_run_with_a_weak_supply_is_no_evidence() -> None:
    """Judge the voltage of the cells as well."""
    record = _record("sky130")
    report = [line for line in record["supply_report"] if not line.startswith("cells_below")]
    assert len(report) == len(record["supply_report"]) - 1
    record["supply_report"] = [*report, "cells_below_limit 2"]

    (problem,) = problems(record, CASES["sky130"])

    assert problem.startswith("a cell lacks its voltage: ")
    assert "cells_below_limit=2" in problem


def test_a_run_with_a_broken_design_rule_is_no_evidence() -> None:
    """Judge the masks as well."""
    record = _record("sky130")
    report = [line for line in record["rules_report"] if not line.startswith("violations ")]
    assert len(report) == len(record["rules_report"]) - 1
    record["rules_report"] = [*report, "violations 4"]

    (problem,) = problems(record, CASES["sky130"])

    assert problem.startswith("the masks break the rules of the process: ")
    assert "violations=4" in problem


def test_a_run_whose_masks_hold_another_circuit_is_no_evidence() -> None:
    """Judge the comparison with the netlist as well."""
    record = _record("sky130")
    record["circuits_report"] = []

    (problem,) = problems(record, CASES["sky130"])

    assert problem.startswith("the masks hold another circuit: ")


def test_a_changed_design_asks_for_a_new_run() -> None:
    """Refuse the record of the slower clock for a design with a faster one."""
    case = CASES["sky130"]
    faster = replace(case, design=replace(case.design, target_frequency_mhz=80.0))

    assert problems(_record("sky130"), faster) == [
        f"{script} is not the script that ran" for script in ("constraints.sdc", "synth.tcl")
    ]


def test_the_check_reads_every_record(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Pass over the stored records and miss each one that is not there."""
    assert main(["--check"]) == 0
    assert capsys.readouterr().out == f"asic-flow-record: {len(CASES)} records hold\n"
    assert check(tmp_path) == [f"{name}.json: there is no record" for name in CASES]


def test_a_changed_source_fails_the_check(tmp_path: Path) -> None:
    """Name the record and the source file when the neuron is not the one that ran."""
    source = CASES["sky130"].source
    for path in (source, *(RECORDS / f"{name}.json" for name in CASES)):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_bytes((REPOSITORY / path).read_bytes())
    assert check(tmp_path) == []

    with open(tmp_path / source, "a", encoding="utf-8") as changed:
        changed.write("\n")

    assert check(tmp_path) == [
        f"{name}.json: {source} is not the source that ran" for name in CASES
    ]


def _run_recorder(tmp_path: Path, **environment: str) -> subprocess.CompletedProcess[str]:
    """Ask for a run in a child process that finds no program on its path."""
    kept = {key: value for key, value in os.environ.items() if key != "PDK_ROOT"}
    return subprocess.run(
        [sys.executable, "-m", "tools.asic_flow_record", "--run", "sky130", "--folder", "."],
        cwd=tmp_path,
        env={
            **kept,
            "PATH": str(tmp_path),
            "PYTHONPATH": os.pathsep.join([str(REPOSITORY / "src"), str(REPOSITORY)]),
            **environment,
        },
        capture_output=True,
        text=True,
        timeout=time_limit(120),
    )


def test_a_run_needs_the_tools_and_the_process(tmp_path: Path) -> None:
    """Say what is missing and write nothing."""
    without_process = _run_recorder(tmp_path)
    without_tools = _run_recorder(tmp_path, PDK_ROOT=str(tmp_path))

    assert without_process.returncode == 2
    assert "a run needs --folder and the variable PDK_ROOT" in without_process.stderr
    assert (without_tools.returncode, without_tools.stdout) == (1, "")
    assert without_tools.stderr == "make, yosys, openroad, sta, klayout not installed\n"
    assert list(tmp_path.iterdir()) == []
