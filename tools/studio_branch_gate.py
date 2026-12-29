# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Compare both views of Studio branch coverage

"""Compare raw and licensed Studio branch results from a single combined trace.

Run from the repository root. Record sha256sum output for the requested
sources in each producer's before file and write pytest JUnit to cases.xml.
Consolidate only that run's measurements into its own .coverage file.
"""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import Any

from coverage import CoverageData
from coverage.exceptions import CoverageException
from defusedxml import ElementTree as ET

from tools.host_limits import time_limit
from tools.studio_guard_manifest import Expectations, expectations

_Reports = dict[str, dict[str, Any]]


def _digest(path: Path) -> str:
    """Hash one measurement input."""
    return sha256(path.read_bytes()).hexdigest()


def _verify(path: str, guard: Expectations, raw: dict[str, Any], approved: dict[str, Any]) -> None:
    """Reject residual gaps and unexpected changes in what the report counts."""
    missing = set(raw["missing_lines"])
    edges = {(a, b) for a, b in raw["missing_branches"]}
    covered = set(raw["executed_lines"])
    taken = {(a, b) for a, b in raw["executed_branches"]}
    excluded = set(approved["excluded_lines"])
    remaining = {(a, b) for a, b in approved["executed_branches"]}
    no_exit = {a for a, _ in edges} - {a for a, _ in taken}
    if (
        raw["excluded_lines"]
        or missing != guard.missing
        or edges != guard.edges
        or not guard.headers <= covered
        or missing & covered
        or edges & taken
        or no_exit
    ):
        raise ValueError(
            f"{path}: raw gaps differ from registered guards or untested header, "
            f"extra lines {sorted(missing - guard.missing)}, absent lines {sorted(guard.missing - missing)}, "
            f"extra outcomes {sorted(edges - guard.edges)}, absent outcomes {sorted(guard.edges - edges)}, "
            f"unexecuted headers {sorted(guard.headers - covered)}, "
            f"decisions without an observed exit {sorted(no_exit)}"
        )
    if (
        approved["missing_lines"]
        or approved["missing_branches"]
        or excluded - guard.excluded
        or not missing <= excluded
        or covered - excluded != set(approved["executed_lines"])
    ):
        raise ValueError(
            f"{path}: unexplained exclusions or residual misses, "
            f"unregistered exclusions {sorted(excluded - guard.excluded)}"
        )
    # Coverage counts a decision only if at least two exits survive the exclusions.
    # Entering an excluded guard can therefore hide both outcomes of its predecessor.
    outcomes = taken | edges
    exits = Counter(a for a, b in outcomes if b not in excluded)
    hidden = excluded | {a for a, b in outcomes if b in excluded and exits[a] < 2}
    if remaining != {(a, b) for a, b in taken if a not in hidden}:
        raise ValueError(f"{path}: unexpected change in executed branches")


def _reports(trace: Path, sources: dict[str, str]) -> _Reports:
    """Recompute both views and bind each to the same immutable input digests."""
    reports = {}
    trace_hash = _digest(trace)
    config = Path("tests/studio_raw_branches.coveragerc").read_text(encoding="utf-8")
    approved = config.replace(
        "exclude_lines =\n", "exclude_lines = pragma: no cover - named invariant\n"
    ).replace("partial_branches =", "partial_branches = pragma: no branch - named invariant")
    env = dict(os.environ, COVERAGE_FILE=str(trace), STUDIO_BRANCH_SOURCES=",".join(sources))
    with TemporaryDirectory() as directory:
        rc = Path(directory) / "report.rc"
        for name, settings in (("raw", config), ("approved", approved)):
            rc.write_text(settings, encoding="utf-8")
            target = Path(directory) / "report.json"
            subprocess.run(
                [sys.executable, "-m", "coverage", "json", "--rcfile", str(rc), "-o", str(target)],
                env=env,
                check=True,
                timeout=time_limit(120),
            )
            data = json.loads(target.read_text(encoding="utf-8"))
            if (
                data["meta"]["branch_coverage"] is not True
                or data["files"].keys() != sources.keys()
                or trace_hash != _digest(trace)
                or sources != {p: _digest(Path(p)) for p in sources}
            ):
                raise ValueError("branch report inputs changed or wrong files measured")
            data["meta"].update(trace_sha256=trace_hash, source_sha256=sources)
            reports[name] = data
    return reports


def _measurement(report: dict[str, Any]) -> str:
    """Compare every field except generation time, preserving JSON number types."""
    meta = {key: value for key, value in report["meta"].items() if key != "timestamp"}
    return json.dumps({**report, "meta": meta}, sort_keys=True, allow_nan=False)


def check_report_pair(directory: Path, paths: list[str]) -> None:
    """Replay a transferred pair with the same source, settings and coverage version.

    Check the original trace against both complete reports and the guard register.
    Only the producer command checks the test outcomes and builds the trace.

    Parameters
    ----------
    directory : Path
        Directory containing the trace and both JSON reports.
    paths : list[str]
        Repository-relative sources selected for the measurement.

    Raises
    ------
    OSError
        A file cannot be read.
    ValueError
        The measurements disagree with the trace or registered exceptions.
    subprocess.SubprocessError
        The coverage command failed or timed out.
    """
    _check_saved(directory, paths, measured=None)


def _check_saved(directory: Path, paths: list[str], measured: _Reports | None) -> None:
    """Use the original calculation during publication and a fresh one on transfer."""
    guards = expectations(paths)
    sources = {path: _digest(Path(path)) for path in guards}
    trace_hash = _digest(directory / "trace")
    raw = json.loads((directory / "raw.json").read_bytes())
    approved = json.loads((directory / "approved.json").read_bytes())
    for report in (raw, approved):
        meta = report["meta"]
        if (
            meta["branch_coverage"] is not True
            or meta["trace_sha256"] != trace_hash
            or meta["source_sha256"] != sources
            or report["files"].keys() != sources.keys()
        ):
            raise ValueError("stored report disagrees with trace or sources")
    if raw["meta"]["version"] != approved["meta"]["version"]:
        raise ValueError("coverage versions differ")
    for path, guard in guards.items():
        _verify(path, guard, raw["files"][path], approved["files"][path])
    if measured is None:
        measured = _reports(directory / "trace", sources)
    for name, stored in (("raw", raw), ("approved", approved)):
        if _measurement(stored) != _measurement(measured[name]):
            raise ValueError(f"{name} report differs from replay of the trace")


def _producer(directory: Path, sources: dict[str, str]) -> None:
    """Require an unchanged source list and a successful, nonempty pytest run."""
    entries = (directory / "before").read_text(encoding="utf-8").splitlines()
    if sorted(entries) != sorted(f"{digest}  {path}" for path, digest in sources.items()):
        raise ValueError("source digest mismatch")
    (suite,) = ET.parse(directory / "cases.xml").findall("testsuite")
    cases = suite.findall("testcase")
    if (
        not cases
        or len(cases) != int(suite.attrib["tests"])
        or any(int(suite.attrib[key]) for key in ("failures", "errors", "skipped"))
        or any(child.tag in {"failure", "error", "skipped"} for case in cases for child in case)
    ):
        raise ValueError(f"{directory.name}: incomplete or unsuccessful pytest run")


def _combine(producers: list[Path], sources: dict[str, str], trace: Path) -> None:
    """Merge exactly the branch data accompanying each successful pytest result."""
    combined = CoverageData(basename=str(trace))
    selected = {os.path.abspath(name) for name in sources}
    for directory in producers:
        _producer(directory, sources)
        path = directory / ".coverage"
        if not path.is_file():
            raise ValueError(f"missing coverage data: {path}")
        data = CoverageData(basename=str(path))
        data.read()
        if not data.has_arcs() or not any(
            data.lines(name) for name in data.measured_files() if os.path.abspath(name) in selected
        ):
            raise ValueError(f"no executed branch data for the selected sources: {path}")
        combined.update(data)
    combined.write()


def _publish(producers: list[Path], guards: dict[str, Expectations], output: Path) -> None:
    """Publish the trace and both reports together only after every check passes."""
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    sources = {path: _digest(Path(path)) for path in guards}
    with TemporaryDirectory(dir=output.parent) as directory:
        staged = Path(directory) / "reports"
        staged.mkdir()
        trace = staged / "trace"
        _combine(producers, sources, trace)
        measured = _reports(trace, sources)
        for name, report in measured.items():
            (staged / f"{name}.json").write_text(json.dumps(report) + "\n", encoding="utf-8")
        _check_saved(staged, list(guards), measured)
        staged.rename(output)


def main() -> int:
    """Validate a combined Studio trace and write the two views for review.

    Returns
    -------
    int
        Zero on agreement, one on a discrepancy.

    Raises
    ------
    ValueError
        A digest or version mismatch is converted to a failing exit status.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="append", required=True)
    parser.add_argument("--producer", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        guards = expectations(args.source)
        if len({directory.resolve() for directory in args.producer}) != len(args.producer):
            raise ValueError("duplicate producer")
        _publish(args.producer, guards, args.output)
        for path, guard in guards.items():
            print(
                f"{path}: {len(guard.missing)} registered lines, {len(guard.edges)} registered branches"
            )
    except (
        CoverageException,
        ET.ParseError,
        KeyError,
        ValueError,
        IndexError,
        TypeError,
        OSError,
        subprocess.SubprocessError,
    ) as exc:
        print(f"Studio branch check failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
