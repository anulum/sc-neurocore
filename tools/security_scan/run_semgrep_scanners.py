#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Semgrep scanner runner

"""Run Semgrep with the repository's own policy and judge its report.

The lane passes only on a report that this run wrote, that names no error of the
scan, that covers files, and that holds no finding. Without a judgement the
summary has no count of findings and says why.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.security_scan.scanner_lane import lane_arguments, read_json, run_scanner, write_json

SEMGREP_SCANNER_SCHEMA_VERSION = "sc-neurocore.semgrep-scanner.v2"
#: Seconds that are ample for Semgrep on a host with a free processor.
REFERENCE_SECONDS = 600


def read_semgrep_report(path: Path) -> tuple[int, int]:
    """Count what a Semgrep report found and how many files it covers.

    Parameters
    ----------
    path : Path
        The JSON report that Semgrep wrote.

    Returns
    -------
    tuple[int, int]
        The number of findings and the number of scanned files.

    Raises
    ------
    ValueError
        If the report is unreadable, does not have the form of a Semgrep
        report, names an error of the scan, or covers no file.
    """
    report = read_json("Semgrep", path)
    parts = report if isinstance(report, dict) else {}
    results, errors, paths = parts.get("results"), parts.get("errors"), parts.get("paths")
    scanned = paths.get("scanned") if isinstance(paths, dict) else None
    if not (isinstance(results, list) and isinstance(errors, list) and isinstance(scanned, list)):
        raise ValueError("The Semgrep report lacks its lists of results, errors and scanned files.")
    if errors:
        raise ValueError(
            f"Semgrep reports {len(errors)} errors of the scan, the first: {errors[0]}"
        )
    if not scanned:
        raise ValueError("Semgrep scanned no file.")
    return len(results), len(scanned)


def run_semgrep_scanner(*, repo_root: Path, output_dir: Path) -> dict[str, Any]:
    """Run Semgrep over the sources and tools of a checkout and write its summary.

    Parameters
    ----------
    repo_root : Path
        Checkout with the policy ``.semgrep.yml`` and the folders to scan.
    output_dir : Path
        Packet root. The report, the summary and the receipts of the process go
        below its folder ``security``.

    Returns
    -------
    dict[str, Any]
        The summary: whether the lane passed, the counts of findings and scanned
        files, or None for both and the ``problem`` if there is no judgement.
    """
    security_dir = output_dir.resolve() / "security"
    report = security_dir / "semgrep.json"
    command = ["semgrep", "scan", "--config", str(repo_root.resolve() / ".semgrep.yml")]
    command += ["--metrics", "off", "--disable-version-check"]
    command += ["--json", "--error", "--output", str(report), "src", "tools"]
    run = run_scanner(
        "Semgrep", command, repo_root=repo_root, report=report, reference_seconds=REFERENCE_SECONDS
    )
    findings: int | None = None
    scanned: int | None = None
    problem = run.problem
    if problem is None:
        try:
            findings, scanned = read_semgrep_report(report)
        except ValueError as error:
            problem = str(error)
    summary = {
        "schema_version": SEMGREP_SCANNER_SCHEMA_VERSION,
        "passed": run.returncode == 0 and findings == 0,
        "command": command,
        "artifact": str(report),
        "finding_count": findings,
        "scanned_files": scanned,
        "problem": problem,
        "returncode": run.returncode,
        "stdout_tail": run.stdout_tail,
        "stderr_tail": run.stderr_tail,
    }
    write_json(security_dir / "semgrep_summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    """Run the Semgrep lane and print its summary.

    Parameters
    ----------
    argv : list[str] | None, default=None
        Arguments of the command line; those of the process by default.

    Returns
    -------
    int
        Zero if the lane passed, one otherwise.
    """
    args = lane_arguments("Run Semgrep with the repository's own policy.", argv)
    summary = run_semgrep_scanner(repo_root=args.repo_root, output_dir=args.output_dir)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
