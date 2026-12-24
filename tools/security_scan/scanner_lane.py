# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — one run of an external scanner for the security packet

"""Run an external scanner so that only a judged scan can count as clean.

A scanner that is absent, that its time limit stops, that fails or that writes
no report has judged nothing. :func:`run_scanner` removes what an earlier run
left, lets the scanner take as long as the load of the host makes necessary,
keeps the receipts of its process in the packet, and says in words when there is
no judgement. What a report means is the business of the lane that asked for it.
"""

from __future__ import annotations

import argparse
from collections.abc import Collection
from dataclasses import dataclass
import json
from pathlib import Path
import shutil

from tools.host_limits import Host, time_limit
from tools.security_scan.locked_native_process import execute_command


@dataclass(frozen=True)
class ScannerRun:
    """How one run of a scanner ended.

    Attributes
    ----------
    returncode : int | None
        Exit status, or None if the scanner did not start or was stopped.
    problem : str | None
        Why the run judged nothing, or None if the scanner wrote its report.
    stdout_tail : list[str]
        The last lines of its output.
    stderr_tail : list[str]
        The last lines of its error output.
    """

    returncode: int | None
    problem: str | None
    stdout_tail: list[str]
    stderr_tail: list[str]


def _tail(path: Path, limit: int = 12) -> list[str]:
    return path.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-limit:]


def process_receipts(report: Path) -> Path:
    """Return the folder with the receipts of the process that writes a report.

    Parameters
    ----------
    report : Path
        The report that the scanner writes.

    Returns
    -------
    Path
        The folder beside the report. It holds ``stdout.json`` and ``stderr.log``
        in full.
    """
    return report.with_name(f"{report.stem}-process")


def run_scanner(
    name: str,
    command: list[str],
    *,
    repo_root: Path,
    report: Path,
    reference_seconds: float,
    judged: Collection[int] = frozenset({0, 1}),
    host: Host | None = None,
) -> ScannerRun:
    """Run a scanner once, without anything that an earlier run left.

    Parameters
    ----------
    name : str
        The scanner as the messages call it.
    command : list[str]
        Program and arguments; they must make it write ``report``.
    repo_root : Path
        Checkout in which the scanner runs.
    report : Path
        The report that the scanner writes. A former one is removed first. The
        receipts of the process go into the folder that :func:`process_receipts`
        names.
    reference_seconds : float
        Seconds that are ample on a host with a free processor.
    judged : Collection[int], default=frozenset({0, 1})
        The exit statuses of a scan that came to its end, with or without
        findings.
    host : Host | None, default=None
        The host whose load widens the time limit. The host of this process, read
        now, by default.

    Returns
    -------
    ScannerRun
        The end of the run. Its ``problem`` is None only if the scanner came to
        its end and wrote the report.
    """
    report.parent.mkdir(parents=True, exist_ok=True)
    report.unlink(missing_ok=True)
    receipts = process_receipts(report)
    if receipts.exists():
        shutil.rmtree(receipts)
    returncode, problem = None, None
    try:
        returncode, _ = execute_command(
            command,
            repo_root,
            receipts,
            json_output=False,
            timeout=time_limit(reference_seconds, host=host),
        )
    except (OSError, ValueError) as error:
        problem = f"{name} did not come to its end: {error}"
    else:
        if returncode not in judged:
            problem = f"{name} failed with exit status {returncode}."
        elif not report.is_file():
            problem = f"{name} wrote no report."
    return ScannerRun(
        returncode, problem, _tail(receipts / "stdout.json"), _tail(receipts / "stderr.log")
    )


def read_json(name: str, report: Path) -> object:
    """Read a JSON report.

    Parameters
    ----------
    name : str
        The scanner as the message calls it.
    report : Path
        The report to read.

    Returns
    -------
    object
        The decoded document.

    Raises
    ------
    ValueError
        If the file is not readable JSON.
    """
    try:
        return json.loads(report.read_text(encoding="utf-8"))
    except ValueError as error:
        raise ValueError(f"The {name} report is not readable JSON: {error}") from error


def write_json(path: Path, payload: object) -> None:
    """Write a document in the form that the packet keeps.

    Parameters
    ----------
    path : Path
        File to write; its folder is made when it is missing.
    payload : object
        Document of JSON values.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def lane_arguments(description: str, argv: list[str] | None) -> argparse.Namespace:
    """Read the command line that every lane has.

    Parameters
    ----------
    description : str
        What the lane does, for its help.
    argv : list[str] | None
        Arguments, or None for those of the process.

    Returns
    -------
    argparse.Namespace
        ``repo_root``, the checkout to scan, and ``output_dir``, the packet.
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args(argv)
