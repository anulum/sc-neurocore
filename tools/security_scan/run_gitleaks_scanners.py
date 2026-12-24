#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Gitleaks scanner runner

"""Run Gitleaks over the commits of a checkout and record what it found.

A finding does not fail the lane: the hooks and the push check refuse secrets,
and the packet records what is left for triage. A scan without a report does
fail it, and so does one that read no commit or broke off on the way, which
Gitleaks itself calls clean. The summary then has no count of findings and says
why.

A checkout of depth one has one commit, so its scan covers the present files and
no older ones.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.security_scan.scanner_lane import (
    lane_arguments,
    process_receipts,
    read_json,
    run_scanner,
    write_json,
)

GITLEAKS_SCANNER_SCHEMA_VERSION = "sc-neurocore.gitleaks-scanner.v2"
#: The repository's Gitleaks configuration: the default rules plus reviewed false positives.
GITLEAKS_CONFIG_NAME = ".gitleaks.toml"
#: Seconds that are ample for Gitleaks on a host with a free processor.
REFERENCE_SECONDS = 300


def count_leaks(path: Path) -> int:
    """Count the findings of a Gitleaks report.

    Parameters
    ----------
    path : Path
        The JSON report that Gitleaks wrote.

    Returns
    -------
    int
        The number of findings.

    Raises
    ------
    ValueError
        If the report is unreadable or is not a list.
    """
    report = read_json("Gitleaks", path)
    if not isinstance(report, list):
        raise ValueError("The Gitleaks report is not a list of findings.")
    return len(report)


def commits_scanned(log: Path) -> int:
    """Read from the log of Gitleaks how many commits it scanned.

    Parameters
    ----------
    log : Path
        The error output of Gitleaks in full; an error can stand far above its end.

    Returns
    -------
    int
        The number of commits.

    Raises
    ------
    ValueError
        If the log names no commit, or holds an error. Outside a Git checkout and
        in one without history Gitleaks reports no leaks and ends with status
        zero. It does the same when Git cannot read an older commit, and names
        the number of commits that it had read before.
    """
    lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    broken = [line for line in lines if re.match(r"\S+ (?:ERR|FTL)\b", line)]
    if broken:
        raise ValueError(f"Gitleaks broke off: {broken[0]}")
    matches = [re.search(r"(\d+) commits scanned", line) for line in lines]
    counts = [int(found[1]) for found in matches if found]
    if not counts or counts[-1] == 0:
        raise ValueError("Gitleaks scanned no commit.")
    return counts[-1]


def run_gitleaks_scanner(*, repo_root: Path, output_dir: Path) -> dict[str, Any]:
    """Run Gitleaks over a checkout and write its report and summary.

    When the checkout holds ``.gitleaks.toml``, it is passed with ``--config``
    and its SHA-256 is recorded, so the evidence names the allowlist it ran with.
    The option also outranks the variables ``GITLEAKS_CONFIG`` and
    ``GITLEAKS_CONFIG_TOML``, which Gitleaks follows before the file of the
    checkout. In a checkout without that file they still count.

    Parameters
    ----------
    repo_root : Path
        Git checkout whose commits are scanned.
    output_dir : Path
        Packet root. The report, the summary and the receipts of the process go
        below its folder ``security``.

    Returns
    -------
    dict[str, Any]
        The summary: whether the lane passed, the counts of findings and scanned
        commits, or None for both and the ``problem`` if there is no judgement.
    """
    security_dir = output_dir.resolve() / "security"
    report = security_dir / "gitleaks.json"
    source, config = repo_root.resolve(), repo_root.resolve() / GITLEAKS_CONFIG_NAME
    digest = hashlib.sha256(config.read_bytes()).hexdigest() if config.is_file() else None
    command = ["gitleaks", "detect", "--source", str(source), "--report-format", "json"]
    command += ["--report-path", str(report), "--no-banner", "--no-color", "--redact"]
    if digest is not None:
        command += ["--config", str(config)]
    run = run_scanner(
        "Gitleaks", command, repo_root=source, report=report, reference_seconds=REFERENCE_SECONDS
    )
    findings: int | None = None
    commits: int | None = None
    problem = run.problem
    if problem is None:
        try:
            commits = commits_scanned(process_receipts(report) / "stderr.log")
            findings = count_leaks(report)
        except ValueError as error:
            commits, problem = None, str(error)
    summary = {
        "schema_version": GITLEAKS_SCANNER_SCHEMA_VERSION,
        "passed": problem is None,
        "allowed_to_fail": True,
        "command": command,
        "config": str(config) if digest is not None else None,
        "config_sha256": digest,
        "artifact": str(report),
        "returncode": run.returncode,
        "stdout_tail": run.stdout_tail,
        "stderr_tail": run.stderr_tail,
        "finding_count": findings,
        "scanned_commits": commits,
        "leak_detected": None if findings is None else findings > 0,
        "problem": problem,
    }
    write_json(security_dir / "gitleaks_summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    """Run the Gitleaks lane and print its summary.

    Parameters
    ----------
    argv : list[str] | None, default=None
        Arguments of the command line; those of the process by default.

    Returns
    -------
    int
        Zero if the lane has a judgement, one otherwise.
    """
    args = lane_arguments("Run Gitleaks over the commits of a checkout.", argv)
    summary = run_gitleaks_scanner(repo_root=args.repo_root, output_dir=args.output_dir)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
