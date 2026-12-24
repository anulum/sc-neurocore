#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The docstring findings of a Python file may fall, never rise

"""Hold every Python file to a recorded number of docstring findings.

Two linters read each tracked file under the scopes below. Ruff's ``D`` rules with the numpy
convention ask for a docstring on everything public and check its form. pydoclint, with the options
of ``[tool.pydoclint]`` in ``pyproject.toml``, compares the docstring with the signature: arguments,
returns, yields, raised exceptions and attributes. ``noqa`` comments have no effect.

pydoclint reads only the function's own body, so it also reports a documented exception that a
called function raises. A caller has to know that exception, so only an undocumented one counts.

``tools/docstring_ceiling.toml`` records how many findings of each rule a file had when the ratchet
was introduced. The figures only fall:

* a file with more findings than recorded, or a new file with any, is refused;
* a file with fewer is refused too, until ``--update`` records the lower figure;
* the ledger itself is compared with the one of an earlier commit, so that editing it cannot raise
  a figure. A renamed file keeps its figures.

A measurement that cannot be taken stops the check with status 2.
"""

from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
import tomllib
from collections import Counter
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from importlib import import_module
from pathlib import Path

from tools.complexity_ratchet import RatchetError, text_at
from tools.header_year import write_settled

REPO_ROOT = Path(__file__).resolve().parents[1]
#: Directories whose Python files are measured.
SCOPES = ("src", "tools", "scripts")
#: The recorded findings, relative to the repository root.
LEDGER = "tools/docstring_ceiling.toml"
#: Processes that read files for pydoclint, few enough to leave a workstation usable.
WORKERS = 4
#: How pydoclint words the exceptions of a docstring and of the body in DOC503.
_NAMED = "Raised exceptions in the docstring: "
_RAISED = ". Raised exceptions in the body: "

_HEADER = """\
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Docstring findings of each Python file, by rule

# Written by `python -m tools.docstring_ratchet --update`; a figure falls and never rises.
"""

Findings = dict[str, dict[str, int]]


def _git(root: Path, *arguments: str) -> str:
    """Return the output of a git command, or stop without a verdict."""
    done = subprocess.run(
        ["git", *arguments], cwd=root, capture_output=True, text=True, check=False, timeout=120
    )
    if done.returncode != 0:
        raise RatchetError(f"git {arguments[0]} failed: {done.stderr.strip()}")
    return done.stdout


def tracked_files(root: Path) -> list[str]:
    """List the Python files the ratchet measures.

    Parameters
    ----------
    root : Path
        Root of the repository.

    Returns
    -------
    list[str]
        Every tracked Python file under ``SCOPES`` that exists, relative to the root.

    Raises
    ------
    RatchetError
        Git cannot list them, or there is none.
    """
    listed = _git(root, "ls-files", "-z", "--", *(f"{scope}/*.py" for scope in SCOPES))
    files = [name for name in listed.split("\0") if name and (root / name).is_file()]
    if not files:
        raise RatchetError(f"no tracked Python file under {', '.join(SCOPES)}")
    return files


def checker_options(root: Path) -> dict[str, object]:
    """Read pydoclint's options from ``pyproject.toml``.

    Parameters
    ----------
    root : Path
        Root of the repository.

    Returns
    -------
    dict[str, object]
        The options under the names pydoclint's visitor gives them.

    Raises
    ------
    RatchetError
        There is no ``[tool.pydoclint]`` table.
    """
    text = (root / "pyproject.toml").read_text(encoding="utf-8")
    table = tomllib.loads(text).get("tool", {}).get("pydoclint")
    if not table:
        raise RatchetError("pyproject.toml has no [tool.pydoclint] table")
    options: dict[str, object] = {}
    for key, value in table.items():
        first, *rest = key.split("-")
        options[first + "".join(part.capitalize() for part in rest)] = value
    return options


def _is_defect(code: str, detail: str) -> bool:
    """Tell a finding from an exception that is documented although a called function raises it."""
    if code != "DOC503":
        return code != "DOC502"
    named, raised = detail.removeprefix(_NAMED).removesuffix(".").split(_RAISED)
    documented = tuple(ast.literal_eval(named))
    return not all(name.startswith(documented) for name in ast.literal_eval(raised))


def _signature_findings(options: Mapping[str, object], path: Path) -> dict[str, int]:
    """Count pydoclint's findings in one file by rule."""
    # pydoclint carries no type information, so mypy cannot follow a plain import of it.
    visitor = import_module("pydoclint.visitor").Visitor(**options)
    visitor.visit(ast.parse(path.read_text(encoding="utf-8"), filename=str(path)))
    found = ((str(one.fullErrorCode), str(one.msgPostfix)) for one in visitor.violations)
    return dict(Counter(code for code, detail in found if _is_defect(code, detail)))


def _ruff_findings(root: Path, files: Sequence[str]) -> Findings:
    """Count Ruff's docstring findings by file and rule."""
    done = subprocess.run(
        [
            *(sys.executable, "-m", "ruff", "check", "--isolated", "--ignore-noqa", "--no-cache"),
            *("--select", "D", "--config", 'lint.pydocstyle.convention="numpy"'),
            *("--output-format", "json", "--", *files),
        ],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    # A file Ruff cannot read is only a warning to it, and its exit status stays 0.
    if done.returncode not in (0, 1) or done.stderr.strip():
        raise RatchetError(f"ruff exited {done.returncode}: {done.stderr.strip()}")
    counts: dict[str, Counter[str]] = {}
    for finding in json.loads(done.stdout):
        name = Path(finding["filename"]).relative_to(root).as_posix()
        counts.setdefault(name, Counter())[str(finding["code"])] += 1
    return {name: dict(counter) for name, counter in counts.items()}


def measure(root: Path, files: Sequence[str]) -> Findings:
    """Count the docstring findings of some files.

    Parameters
    ----------
    root : Path
        Root of the repository.
    files : Sequence[str]
        The files, relative to the root.

    Returns
    -------
    Findings
        Each file with findings, to the number of findings of each rule.

    Raises
    ------
    RatchetError
        A linter gave no result.
    """
    found = _ruff_findings(root, files)
    count = partial(_signature_findings, checker_options(root))
    paths = [root / name for name in files]
    if len(files) < 20:
        results = list(map(count, paths))
    else:
        with ProcessPoolExecutor(WORKERS) as pool:
            results = list(pool.map(count, paths, chunksize=20))
    for name, counts in zip(files, results, strict=True):
        if counts:
            found.setdefault(name, {}).update(counts)
    return found


def parse_ledger(text: str) -> Findings:
    """Read the recorded findings.

    Parameters
    ----------
    text : str
        Content of the ledger.

    Returns
    -------
    Findings
        Each file to the number of findings of each rule.

    Raises
    ------
    RatchetError
        The text is not a ledger, or a figure is not a whole number above zero.
    """
    try:
        files = tomllib.loads(text).get("files")
    except tomllib.TOMLDecodeError as error:
        raise RatchetError(f"{LEDGER} is not TOML: {error}") from error
    if not isinstance(files, dict):
        raise RatchetError(f"{LEDGER} needs a [files] table")
    for name, rules in files.items():
        figures = rules.values() if isinstance(rules, dict) else ()
        if not figures or any(type(figure) is not int or figure < 1 for figure in figures):
            raise RatchetError(f"{LEDGER}: {name} needs a whole number above zero for each rule")
    return files


def render_ledger(found: Findings) -> str:
    """Write the ledger of these findings.

    Parameters
    ----------
    found : Findings
        Each file to the number of findings of each rule.

    Returns
    -------
    str
        Content of the ledger: one line for each file, sorted.
    """
    rows = [
        f"{json.dumps(name)} = {{ {', '.join(f'{r} = {n}' for r, n in sorted(rules.items()))} }}\n"
        for name, rules in sorted(found.items())
    ]
    return f"{_HEADER}\n[files]\n{''.join(rows)}"


def renamed_files(root: Path, revision: str) -> dict[str, str]:
    """Find the files that were renamed since an earlier commit.

    Parameters
    ----------
    root : Path
        Root of the repository.
    revision : str
        The earlier commit.

    Returns
    -------
    dict[str, str]
        The new name of each file to its earlier one.
    """
    fields = _git(root, "diff", "--name-status", "-z", "-M", "--diff-filter=R", revision)
    parts = fields.split("\0")[:-1]
    return {parts[i + 2]: parts[i + 1] for i in range(0, len(parts), 3)}


def compare(found: Findings, allowed: Findings, message: str) -> list[str]:
    """List the figures that are above the allowed ones.

    Parameters
    ----------
    found : Findings
        The figures to judge.
    allowed : Findings
        The highest figures; a rule without one allows no finding.
    message : str
        What to say about a figure that is too high, with ``{found}`` and ``{allowed}``.

    Returns
    -------
    list[str]
        One line for each file and rule above its allowed figure.
    """
    problems = []
    for name, rules in sorted(found.items()):
        for rule, count in sorted(rules.items()):
            limit = allowed.get(name, {}).get(rule, 0)
            if count > limit:
                problems.append(f"{name}: {rule} {message.format(found=count, allowed=limit)}")
    return problems


def main(argv: Sequence[str] | None = None) -> int:
    """Check files against the ledger, or lower the ledger to the measurement.

    Parameters
    ----------
    argv : Sequence[str] | None, default=None
        Command-line arguments; those of the process when omitted.

    Returns
    -------
    int
        0 when every figure holds, 1 when one does not, 2 when no verdict is possible.
    """
    parser = argparse.ArgumentParser(description="Hold Python files to their docstring findings.")
    parser.add_argument("files", nargs="*", help="files to measure; every tracked one by default")
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="root of the repository")
    parser.add_argument("--base", default="HEAD", help="commit whose figures may not be exceeded")
    parser.add_argument("--update", action="store_true", help="record the measured findings")
    options = parser.parse_args(argv)
    root: Path = options.root.resolve()
    ledger = root / LEDGER
    try:
        tracked = tracked_files(root)
        files = [name for name in tracked if name in set(options.files)] or tracked
        found = measure(root, files)
        recorded = parse_ledger(ledger.read_text(encoding="utf-8")) if ledger.is_file() else {}
        if options.update:
            kept = {n: r for n, r in recorded.items() if n in tracked and n not in files}
            recorded = kept | found
        judged = {n: r for n, r in recorded.items() if n in files or n not in tracked}
        problems = compare(found, recorded, "{found} findings, {allowed} allowed; repair them")
        problems += compare(judged, found, "below the recorded {found}; run --update to record it")
        earlier_text = text_at(root, options.base, LEDGER)
        if earlier_text is not None:
            earlier = parse_ledger(earlier_text)
            for new, old in renamed_files(root, options.base).items():
                earlier.setdefault(new, earlier.get(old, {}))
            problems += compare(recorded, earlier, "the figure rose from {allowed} to {found}")
    except (RatchetError, OSError, SyntaxError, subprocess.SubprocessError) as error:
        print(f"docstring-ratchet: no verdict: {error}", file=sys.stderr)
        return 2
    for problem in problems:
        print(f"docstring-ratchet: {problem}", file=sys.stderr)
    if problems:
        return 1
    if options.update:
        write_settled(ledger, render_ledger(recorded))
    total = sum(sum(rules.values()) for rules in found.values())
    print(f"docstring-ratchet: {len(files)} files, {total} findings, none above its figure")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
