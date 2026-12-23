# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — tests of the Semgrep lane

"""The Semgrep lane passes on a judged scan alone, never on an absent or unreadable report.

The scans run the real Semgrep. Where it is not installed they are skipped. The
hosted security job installs it from the lock and sets
``SC_NEUROCORE_REQUIRE_SEMGREP=1``, so there an absent Semgrep fails them.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

import pytest

from tools.security_scan.run_semgrep_scanners import (
    SEMGREP_SCANNER_SCHEMA_VERSION,
    main,
    read_semgrep_report,
    run_semgrep_scanner,
)

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "tools/security_scan/run_semgrep_scanners.py"
needs_semgrep = pytest.mark.skipif(
    shutil.which("semgrep") is None and os.environ.get("SC_NEUROCORE_REQUIRE_SEMGREP") != "1",
    reason="needs the Semgrep of requirements/semgrep.txt",
)

CLEAN = "import subprocess\n\nsubprocess.run(['true'], check=True)\n"
SHELL = "import subprocess\n\nsubprocess.run('true', shell=True)\n"


def checkout(root: Path, source: str) -> Path:
    """Make a small checkout under the repository's own policy.

    Parameters
    ----------
    root : Path
        New folder of the checkout.
    source : str
        Text of the one Python file below ``src``.

    Returns
    -------
    Path
        The folder of the checkout.
    """
    for name, text in (("src/a.py", source), ("tools/b.py", CLEAN)):
        (root / name).parent.mkdir(parents=True)
        (root / name).write_text(text, encoding="utf-8")
    shutil.copy(ROOT / ".semgrep.yml", root / ".semgrep.yml")
    return root


def summary_of(packet: Path) -> dict[str, Any]:
    """Read the summary that a run left in its packet.

    Parameters
    ----------
    packet : Path
        Packet root of the run.

    Returns
    -------
    dict[str, Any]
        The summary as written.
    """
    written = json.loads((packet / "security/semgrep_summary.json").read_text(encoding="utf-8"))
    assert isinstance(written, dict)
    return written


@needs_semgrep
def test_a_clean_checkout_passes_with_the_files_it_covers(tmp_path: Path) -> None:
    """A scan without a finding passes, and the summary says how much it saw."""
    summary = run_semgrep_scanner(
        repo_root=checkout(tmp_path / "repo", CLEAN), output_dir=tmp_path / "packet"
    )

    assert (summary["passed"], summary["problem"]) == (True, None)
    assert (summary["finding_count"], summary["scanned_files"]) == (0, 2)
    assert summary["schema_version"] == SEMGREP_SCANNER_SCHEMA_VERSION
    assert summary == summary_of(tmp_path / "packet")
    receipt = json.loads((tmp_path / "packet/security/semgrep-process/receipt.json").read_text())
    assert receipt["limit_seconds"] >= 600


@needs_semgrep
def test_a_finding_of_the_policy_fails_the_command(tmp_path: Path) -> None:
    """The command ends with one and counts the finding; it runs outside the repository."""
    repository = checkout(tmp_path / "repo", SHELL)
    done = subprocess.run(
        [sys.executable, str(TOOL), "--repo-root", "repo", "--output-dir", "packet"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )

    assert done.returncode == 1, done.stderr
    summary = json.loads(done.stdout)
    assert summary == summary_of(tmp_path / "packet")
    assert (summary["passed"], summary["finding_count"], summary["returncode"]) == (False, 1, 1)
    assert summary["problem"] is None
    assert summary["command"][3] == str(repository / ".semgrep.yml")


@needs_semgrep
def test_a_policy_that_semgrep_refuses_is_a_failure_without_a_count(tmp_path: Path) -> None:
    """Semgrep that cannot read its rules has judged nothing."""
    repository = checkout(tmp_path / "repo", CLEAN)
    (repository / ".semgrep.yml").write_text("rules: 7\n", encoding="utf-8")
    summary = run_semgrep_scanner(repo_root=repository, output_dir=tmp_path / "packet")

    assert (summary["passed"], summary["finding_count"]) == (False, None)
    assert summary["problem"] == f"Semgrep failed with exit status {summary['returncode']}."


@needs_semgrep
def test_folders_without_a_source_are_no_clean_scan(tmp_path: Path) -> None:
    """Semgrep ends with zero there, but it has covered no file."""
    repository = tmp_path / "repo"
    for name in ("src", "tools"):
        (repository / name).mkdir(parents=True)
    shutil.copy(ROOT / ".semgrep.yml", repository / ".semgrep.yml")

    summary = run_semgrep_scanner(repo_root=repository, output_dir=tmp_path / "packet")

    assert (summary["passed"], summary["finding_count"]) == (False, None)
    assert summary["problem"] == "Semgrep scanned no file.", summary


def test_an_absent_semgrep_does_not_pass_on_the_report_of_an_earlier_run(tmp_path: Path) -> None:
    """The former report and receipts go before the run, so they cannot speak for it."""
    security = tmp_path / "packet/security"
    (security / "semgrep-process").mkdir(parents=True)
    (security / "semgrep-process/stderr.log").write_text("of the run before", encoding="utf-8")
    former = {"results": [], "errors": [], "paths": {"scanned": ["src/a.py"]}}
    (security / "semgrep.json").write_text(json.dumps(former), encoding="utf-8")
    empty = tmp_path / "bin"
    empty.mkdir()
    done = subprocess.run(
        [sys.executable, str(TOOL), "--output-dir", str(tmp_path / "packet")],
        env={**os.environ, "PATH": str(empty)},
        capture_output=True,
        text=True,
        check=False,
    )

    assert done.returncode == 1, done.stderr
    summary = summary_of(tmp_path / "packet")
    assert (summary["passed"], summary["finding_count"], summary["scanned_files"]) == (
        False,
        None,
        None,
    )
    assert "semgrep" in summary["problem"]
    assert summary["stderr_tail"] == []
    assert not (security / "semgrep.json").exists()


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("", "not readable JSON"),
        ('{"results": [', "not readable JSON"),
        ("[]", "lacks its lists"),
        ('{"errors": [], "paths": {"scanned": ["a"]}}', "lacks its lists"),
        ('{"results": [], "paths": {"scanned": ["a"]}}', "lacks its lists"),
        ('{"results": [], "errors": [], "paths": []}', "lacks its lists"),
        ('{"results": [], "errors": [], "paths": {"scanned": []}}', "scanned no file"),
        (
            '{"results": [], "errors": [{"type": "Timeout"}], "paths": {"scanned": ["a"]}}',
            "1 errors of the scan, the first: {'type': 'Timeout'}",
        ),
    ],
)
def test_a_report_that_judges_nothing_is_refused(tmp_path: Path, text: str, reason: str) -> None:
    """A cut, foreign, empty or failed report raises, and says what is wrong."""
    report = tmp_path / "semgrep.json"
    report.write_text(text, encoding="utf-8")

    with pytest.raises(ValueError, match=reason.replace("{", r"\{").replace("}", r"\}")):
        read_semgrep_report(report)


def test_the_findings_and_the_files_of_a_report_are_counted(tmp_path: Path) -> None:
    """The counts are the lengths of the two lists."""
    report = tmp_path / "semgrep.json"
    report.write_text(
        '{"results": [{}, {}], "errors": [], "paths": {"scanned": ["a", "b", "c"]}}',
        encoding="utf-8",
    )

    assert read_semgrep_report(report) == (2, 3)


@needs_semgrep
def test_the_command_passes_on_a_clean_checkout(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The exit of the command is that of the lane, and it prints the summary."""
    code = main(
        [
            "--repo-root",
            str(checkout(tmp_path / "repo", CLEAN)),
            "--output-dir",
            str(tmp_path / "packet"),
        ]
    )

    assert code == 0
    assert json.loads(capsys.readouterr().out) == summary_of(tmp_path / "packet")
