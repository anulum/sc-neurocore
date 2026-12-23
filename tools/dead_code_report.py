#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — List the package's names that no Python code uses, for a person to review

"""Write the list of names in the package that no Python code in the repository uses.

Vulture reads the package together with the tests, tools, scripts, benchmarks and examples, and the
report keeps what it found in ``src``. The list is for a person to review: the count never fails the
command, nothing is removed, and there is no list of accepted names that would hide one. Only a scan
that did not finish, or whose output cannot be read, ends with status 2.

``docs/development/dead_code_triage.md`` records what the review of a report found.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from os import devnull
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
#: Directories Vulture reads. A name of the package counts as used when any of them uses it.
SCOPES = ("src", "tests", "tools", "scripts", "benchmarks", "examples")
#: Vulture's own default: below it, it reports nothing.
MIN_CONFIDENCE = 60
#: From this confidence on, no use elsewhere could make the name needed; the summary lists them.
CERTAIN = 90

_FINDING = re.compile(
    r"(?P<path>[^:]+):(?P<line>\d+): (?P<what>.+) \((?P<confidence>\d+)% confidence\)"
)


class ReportError(RuntimeError):
    """Raised when the scan gives no result that can be reported."""


@dataclass(frozen=True)
class Candidate:
    """One name that no Python code uses.

    Attributes
    ----------
    path : str
        The file, relative to the repository root.
    line : int
        The line of the definition.
    what : str
        Vulture's description, for example ``unused function 'decode'``.
    confidence : int
        Vulture's confidence in per cent.
    """

    path: str
    line: int
    what: str
    confidence: int

    @property
    def kind(self) -> str:
        """Vulture's description without the name."""
        return self.what.split(" '")[0]


def parse(output: str) -> list[Candidate]:
    """Read Vulture's findings.

    Parameters
    ----------
    output : str
        What Vulture wrote to its standard output.

    Returns
    -------
    list[Candidate]
        The findings in Vulture's order.

    Raises
    ------
    ReportError
        If a line is not a finding.
    """
    found = []
    for line in output.splitlines():
        match = _FINDING.fullmatch(line)
        if match is None:
            raise ReportError(f"unexpected line in Vulture's output: {line!r}")
        found.append(
            Candidate(match["path"], int(match["line"]), match["what"], int(match["confidence"]))
        )
    return found


def scan(root: Path) -> list[Candidate]:
    """Run Vulture on the repository and keep what it found in the package.

    Parameters
    ----------
    root : Path
        The repository root. A scope that does not exist there is left out.

    Returns
    -------
    list[Candidate]
        The findings under ``src``.

    Raises
    ------
    ReportError
        If the scan failed, or it could not read a file.
    """
    scopes = [scope for scope in SCOPES if (root / scope).is_dir()]
    command = [sys.executable, "-I", "-m", "vulture", "--config", devnull]
    command += ["--min-confidence", str(MIN_CONFIDENCE), *scopes]
    result = subprocess.run(command, cwd=root, capture_output=True, encoding="utf-8", check=False)
    # Vulture ends with 0 without findings and with 3 when it has some.
    if result.returncode not in (0, 3) or result.stderr:
        raise ReportError(f"Vulture ended with {result.returncode}: {result.stderr.strip()}")
    return [found for found in parse(result.stdout) if found.path.startswith("src/")]


def summary(candidates: Sequence[Candidate], revision: str) -> str:
    """Describe a report in Markdown.

    Parameters
    ----------
    candidates : Sequence[Candidate]
        The findings under ``src``.
    revision : str
        The commit the scan read.

    Returns
    -------
    str
        The number of findings of each kind, and every finding Vulture is certain of.
    """
    lines = [f"## Names of the package that no Python code uses, at `{revision}`", ""]
    lines += [f"{len(candidates)} candidates for review. The number does not fail the job.", ""]
    lines += ["| Kind | Candidates |", "| --- | ---: |"]
    kinds = Counter(found.kind for found in candidates)
    lines += [f"| {kind} | {count} |" for kind, count in sorted(kinds.items())]
    certain = [found for found in candidates if found.confidence >= CERTAIN]
    if certain:
        lines += ["", f"Certain ({CERTAIN} % and more):", ""]
        lines += [f"- `{found.path}:{found.line}` {found.what}" for found in certain]
    return "\n".join(lines) + "\n"


def write_report(root: Path, directory: Path) -> str:
    """Scan the repository and write the report.

    Parameters
    ----------
    root : Path
        The repository root.
    directory : Path
        A directory that does not exist yet. It receives ``findings.txt`` and ``summary.md``.

    Returns
    -------
    str
        The summary.

    Raises
    ------
    ReportError
        If the commit cannot be read or the scan gives no result.
    """
    head = subprocess.run(
        ["git", "rev-parse", "--verify", "HEAD"],
        cwd=root,
        capture_output=True,
        encoding="utf-8",
        check=False,
    )
    if head.returncode:
        raise ReportError(f"no commit to report on: {head.stderr.strip()}")
    candidates = scan(root)
    text = summary(candidates, head.stdout.strip())
    directory.mkdir(parents=True)
    rows = [f"{c.path}:{c.line}: {c.what} ({c.confidence}% confidence)\n" for c in candidates]
    (directory / "findings.txt").write_text("".join(rows), "utf-8")
    (directory / "summary.md").write_text(text, "utf-8")
    return text


def main(argv: Sequence[str] | None = None) -> int:
    """Write the report and print its summary.

    Parameters
    ----------
    argv : Sequence[str] | None, default=None
        The command line without the program name.

    Returns
    -------
    int
        0 when the report was written, whatever it holds, and 2 when there is none.
    """
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("directory", type=Path, help="new directory for the report")
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="repository to scan")
    args = parser.parse_args(argv)
    try:
        print(write_report(args.root, args.directory), end="")
    except (ReportError, OSError) as error:
        print(f"dead-code report: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
