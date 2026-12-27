# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The evidence check of the formal network contracts

"""The evidence check accepts reports of real runs and refuses altered, missing or refuted ones."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from tools.host_limits import time_limit
from tools.verify_formal_network_evidence import main

ROOT = Path(__file__).resolve().parents[2]
needs_solver = pytest.mark.skipif(
    not (shutil.which("sby") and shutil.which("yices-smt2")),
    reason="SymbiYosys or Yices is not installed",
)
Change = Callable[[dict[str, Any], Path], None]


def check(
    directory: Path, *arguments: str, change: Change | None = None, output: int = 0
) -> tuple[int, dict[str, Any]]:
    """Run the check in this process and return its exit code and summary.

    Parameters
    ----------
    directory : Path
        Folder of the evidence and of the summary.
    *arguments : str
        Further arguments of the tool.
    change : Change | None, default=None
        Alters the report of one output after the command has written it.
    output : int, default=0
        The output whose report is altered.

    Returns
    -------
    tuple[int, dict[str, Any]]
        Exit code and summary.
    """

    def run(command: list[str], **options: Any) -> subprocess.CompletedProcess[str]:
        completed = subprocess.run(command, **options, timeout=time_limit(300))
        if change is not None and command[command.index("--output-index") + 1] == str(output):
            report = Path(command[command.index("--out") + 1])
            payload = json.loads(report.read_text("utf-8"))
            change(payload, report)
            if report.exists():
                report.write_text(json.dumps(payload), encoding="utf-8")
        return completed

    summary = directory / "summary.json"
    places = ["--output", str(directory / "evidence"), "--summary", str(summary)]
    code = main([*places, "--formal-depth", "10", *arguments], runner=run)
    return code, json.loads(summary.read_text("utf-8"))


def check_without_solver(directory: Path, *arguments: str) -> dict[str, Any]:
    """Run the check as a program on a search path without SymbiYosys and return its summary."""
    environment = os.environ | {"PATH": str(directory), "PYTHONPATH": f"{ROOT / 'src'}"}
    completed = subprocess.run(
        [sys.executable, "tools/verify_formal_network_evidence.py", *arguments]
        + ["--output", str(directory / "evidence")],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=time_limit(300),
    )
    summary: dict[str, Any] = json.loads(completed.stdout)
    assert completed.returncode == (0 if summary["passed"] else 1), completed.stderr
    return summary


@needs_solver
def test_the_default_contracts_are_decided_for_every_output(tmp_path: Path) -> None:
    """Where SymbiYosys is installed, the evidence of each output is a decided run."""
    code, summary = check(tmp_path)
    assert (code, summary["passed"], summary["error"]) == (0, True, None)
    assert summary["symbiyosys_requested"] is True
    manifest = json.loads((tmp_path / "evidence/formal_network_coverage_manifest.json").read_text())
    assert manifest == summary["coverage_manifest"]
    assert manifest["covered_outputs"] == [0, 1] and manifest["all_outputs_covered"] is True
    assert [entry["symbiyosys_status"] for entry in manifest["reports"]] == ["passed", "passed"]


@needs_solver
def test_a_refuted_contract_is_no_evidence(tmp_path: Path) -> None:
    """A contract that the circuit breaks ends the check at the first output."""
    code, summary = check(tmp_path, "--coactivation-cap", "1")
    assert (code, summary["passed"]) == (1, False)
    assert summary["error"] == "output 0: formal verify-network exited with 1"
    assert "SymbiYosys failed: returncode=2" in summary["commands"][0]["stdout"]
    assert summary["coverage_manifest"]["covered_outputs"] == []


def test_without_the_tool_the_files_and_reports_are_checked(tmp_path: Path) -> None:
    """The summary says that no run was asked for; every given contract is in the reports."""
    contracts = ["--antagonistic-pair", "0,1", "--temporal-separation", "0,1,2"]
    summary = check_without_solver(tmp_path, *contracts, "--population-inactivity", "3")
    assert (summary["passed"], summary["symbiyosys_requested"]) == (True, False)
    for index, entry in enumerate(summary["coverage_manifest"]["reports"]):
        assert entry["symbiyosys_status"] == "not_requested"
        assert entry["rate_bound"]["output_index"] == entry["refractory"]["output_index"] == index
        assert entry["refractory"]["refractory_cycles"] == 1
        assert entry["antagonistic_exclusion"]["output_b"] == 1
        assert entry["temporal_separation"]["separation_cycles"] == 2
        assert entry["population_coactivation"]["max_active_outputs"] == 2
        assert entry["population_silence"]["silence_cycles"] == 1
        assert entry["population_inactivity"]["max_silent_cycles"] == 3


def test_one_output_has_no_contract_between_outputs(tmp_path: Path) -> None:
    """With a single output the contracts about several outputs are left out."""
    summary = check_without_solver(tmp_path, "--output-width", "1")
    assert summary["passed"] is True
    (entry,) = summary["coverage_manifest"]["reports"]
    assert entry["population_coactivation"] is None and entry["population_silence"] is None
    assert entry["antagonistic_exclusion"] is None and entry["temporal_separation"] is None


def _set(contract: str, field: str, value: object) -> Change:
    """Return a change of one field of a contract in the report."""

    def change(payload: dict[str, Any], _: Path) -> None:
        payload[contract][field] = value

    return change


def _drop(contract: str) -> Change:
    """Return a change that takes a contract out of the report."""

    def change(payload: dict[str, Any], _: Path) -> None:
        payload[contract] = None

    return change


def _move_job(payload: dict[str, Any], report: Path) -> None:
    """Point the report at a job file outside its folder."""
    outside = report.parents[2] / "outside.sby"
    outside.write_text("job\n", encoding="utf-8")
    payload["artifacts"]["sby"] = payload["symbiyosys"]["sby"] = str(outside)


PAIR = ("--antagonistic-pair", "0,1", "--formal-mode", "cover")
APART = ("--temporal-separation", "0,1,2", "--formal-mode", "cover")
QUIET = ("--population-inactivity", "3", "--formal-mode", "cover")


@pytest.mark.parametrize(
    ("arguments", "change", "message"),
    [
        ((), _set("network", "output_width", 3), "network.output_width does not match"),
        ((), _set("rate_bound", "output_index", 1), "rate_bound.output_index does not match"),
        ((), _set("refractory", "output_index", 1), "refractory.output_index does not match"),
        ((), _set("population_coactivation", "max_active_outputs", 1), "coactivation_cap"),
        ((), _set("population_silence", "silence_cycles", 2), "does not match manifest"),
        (PAIR, _drop("antagonistic_exclusion"), "antagonistic"),
        (APART, _set("temporal_separation", "separation_cycles", 3), "does not match manifest"),
        (QUIET, _set("population_inactivity", "max_silent_cycles", 4), "does not match manifest"),
        ((), _move_job, "outside artifact_root"),
    ],
)
def test_an_altered_report_is_refused(
    tmp_path: Path, arguments: tuple[str, ...], change: Change, message: str
) -> None:
    """A report that says something else than the contracts of the check is no evidence."""
    code, summary = check(tmp_path, *arguments, change=change)
    assert (code, summary["passed"]) == (1, False)
    assert summary["error"].startswith("output 0: ") and message in summary["error"]


def test_a_missing_report_is_named(tmp_path: Path) -> None:
    """The error names the output without a report; the other one stays covered."""
    code, summary = check(tmp_path, change=lambda _, report: report.unlink(), output=1)
    assert (code, summary["passed"]) == (1, False)
    assert summary["error"].startswith("output 1: ")
    assert "formal_rate_bound_report.json" in summary["error"]
    assert summary["coverage_manifest"]["covered_outputs"] == [0]
