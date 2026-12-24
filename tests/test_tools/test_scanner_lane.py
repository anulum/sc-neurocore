# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — tests of the common part of the scanner lanes

"""A run of a scanner has a judgement only if the program ended and wrote its report.

The programs here are short Python programs, run as processes like a scanner.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

from tools.host_limits import Host
from tools.security_scan.scanner_lane import (
    ScannerRun,
    lane_arguments,
    read_json,
    run_scanner,
    write_json,
)

WRITE = "import pathlib, sys; pathlib.Path(sys.argv[1]).write_text('[]'); print('done')"


def run(tmp_path: Path, program: str, *, seconds: float = 60.0) -> tuple[ScannerRun, Path]:
    """Run a Python program that gets the path of the report as its argument.

    Parameters
    ----------
    tmp_path : Path
        Folder of the test; the packet is made in it.
    program : str
        Text of the program.
    seconds : float, default=60.0
        Reference of the time limit.

    Returns
    -------
    tuple[ScannerRun, Path]
        The end of the run and the path of the report.
    """
    report = tmp_path / "packet" / "scan.json"
    command = [sys.executable, "-c", program, str(report)]
    ended = run_scanner(
        "The program", command, repo_root=tmp_path, report=report, reference_seconds=seconds
    )
    return ended, report


def test_a_run_that_wrote_its_report_has_no_problem(tmp_path: Path) -> None:
    """The run keeps its status and output, and its receipts lie beside the report."""
    ended, report = run(tmp_path, WRITE)

    assert ended == ScannerRun(0, None, ["done"], [])
    assert read_json("scan", report) == []
    receipt = json.loads((report.parent / "scan-process/receipt.json").read_text("utf-8"))
    assert receipt["limit_seconds"] >= 60


def test_a_status_of_findings_is_a_judgement_and_another_one_is_not(tmp_path: Path) -> None:
    """Status one means findings by default; a failure keeps the end of its log."""
    assert run(tmp_path, f"{WRITE}; sys.exit(1)")[0].problem is None

    ended, _ = run(tmp_path, f"{WRITE}; print('no rules', file=sys.stderr); sys.exit(2)")

    assert (ended.returncode, ended.problem) == (2, "The program failed with exit status 2.")
    assert ended.stderr_tail == ["no rules"]


def test_a_run_keeps_the_last_twelve_lines_of_each_output(tmp_path: Path) -> None:
    """The end of a long log says how the run ended; the receipts hold all of it."""
    program = f"{WRITE}; [print(i, file=f) for i in range(40) for f in (sys.stdout, sys.stderr)]"

    ended, report = run(tmp_path, program)

    assert ended.stdout_tail == ended.stderr_tail == [str(line) for line in range(28, 40)]
    whole = (report.parent / "scan-process/stderr.log").read_text("utf-8")
    assert whole.split() == [str(line) for line in range(40)]


def test_the_time_limit_follows_the_load_of_the_host(tmp_path: Path) -> None:
    """Ten tasks for two processors make the reference five times as long."""
    report = tmp_path / "scan.json"
    command = [sys.executable, "-c", WRITE, str(report)]
    host = Host(processors=2, load=10.0)

    run_scanner(
        "The program",
        command,
        repo_root=tmp_path,
        report=report,
        reference_seconds=60.0,
        host=host,
    )

    receipt = json.loads((tmp_path / "scan-process/receipt.json").read_text("utf-8"))
    assert receipt["limit_seconds"] == 300.0


def test_a_former_report_does_not_stand_for_a_run_without_one(tmp_path: Path) -> None:
    """The former report and the former receipts go before the run."""
    _, report = run(tmp_path, WRITE)

    ended, _ = run(tmp_path, "")

    assert ended == ScannerRun(0, "The program wrote no report.", [], [])
    assert not report.exists()


def test_a_program_that_is_absent_or_stopped_has_no_status(tmp_path: Path) -> None:
    """Both say in words that the program did not come to its end."""
    report = tmp_path / "packet" / "scan.json"
    absent = run_scanner(
        "The scanner",
        [str(tmp_path / "no-such-scanner")],
        repo_root=tmp_path,
        report=report,
        reference_seconds=60.0,
    )
    stopped, _ = run(tmp_path, "import time; time.sleep(3600)", seconds=0.05)

    assert absent.returncode is None and stopped.returncode is None
    assert absent.problem is not None and "no-such-scanner" in absent.problem
    assert stopped.problem is not None
    assert stopped.problem.startswith("The program did not come to its end: ")


def test_a_report_that_is_no_json_is_refused_by_name(tmp_path: Path) -> None:
    """Text that was cut and bytes that are no text are both refused."""
    report = tmp_path / "scan.json"
    for content in (b"[1, ", b"\xff\xfe"):
        report.write_bytes(content)
        with pytest.raises(ValueError, match="The scan report is not readable JSON"):
            read_json("scan", report)


def test_a_document_is_written_in_one_form(tmp_path: Path) -> None:
    """Keys are sorted, the file ends with a line feed, and a missing folder is made."""
    write_json(tmp_path / "new" / "a.json", {"b": 1, "a": [2]})

    written = (tmp_path / "new" / "a.json").read_text("utf-8")
    assert written == '{\n  "a": [\n    2\n  ],\n  "b": 1\n}\n'


def test_a_lane_scans_its_own_checkout_unless_told(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The packet must be named; the checkout is the one that holds the lane."""
    arguments = lane_arguments("Scan.", ["--output-dir", str(tmp_path)])

    assert arguments.repo_root == Path(__file__).resolve().parents[2]
    assert arguments.output_dir == tmp_path
    with pytest.raises(SystemExit):
        lane_arguments("Scan.", [])
    assert "--output-dir" in capsys.readouterr().err
