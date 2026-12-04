# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Coverage exclusion ratchet against a trusted base revision

"""Refuse any coverage exclusion that a trusted base revision does not already have.

Coverage excludes code in three ways: an inline pragma, a line matching an
``exclude_lines`` pattern of ``pyproject.toml`` (with the block it opens), and a file
matching a run ``omit`` glob. The ratchet compares the working tree with a trusted base
revision and fails when the candidate excludes anything the base did not:

* the recorded inventory ``tests/fixtures/coverage_exclusions.json`` (inline pragmas,
  licensed pragmas, ``exclude_lines`` and ``omit``) gains an entry;
* an added line of a tracked ``src`` Python file is an executable statement that
  coverage would exclude: a new pragma, a new pattern match, or new code inside a block
  an existing pattern already excludes;
* an added line falls in a file that an ``omit`` glob excludes; or
* a tracked ``src`` Python file is omitted by the candidate's globs but not by the
  base's.

Removing an exclusion always passes, so exclusions can only shrink towards real full
coverage. The comparison runs with coverage's own parser and glob matcher. CI runs the
copy of this file that the base revision records, so a candidate cannot weaken the
check it is judged by.

A base given as the all-zero object name, which GitHub sends for the first push of a
branch, or as an empty string means the candidate's first parent.

Usage::

    python tools/coverage_exclusion_ratchet.py check --base REVISION [--root PATH]

Exit status 0 when nothing was added, 1 when an exclusion was added, and 2 when an
input is unusable. The tool needs coverage; without it the import fails and the run
fails closed.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tomllib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from coverage.exceptions import NotPython
from coverage.files import GlobMatcher
from coverage.misc import join_regex
from coverage.parser import PythonParser

INVENTORY = "tests/fixtures/coverage_exclusions.json"
PYPROJECT = "pyproject.toml"
SOURCE = "src"

#: The inventory lists the ratchet compares, in report order.
KINDS = ("pragmas", "licensed", "exclude_lines", "omit")

#: The object name GitHub sends as ``github.event.before`` for a branch's first push.
NULL_REVISION = "0" * 40

#: A unified-diff hunk header; group 1 is the first new line, group 2 the new count.
HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")

_GIT_TIMEOUT_SECONDS = 120


class RatchetInputError(RuntimeError):
    """Raised when the base revision or an input cannot be read as required."""


def _git(root: Path, *arguments: str) -> str:
    """Run one Git command in ``root`` and return its standard output.

    Parameters
    ----------
    root : Path
        Working tree of the repository.
    *arguments : str
        Git arguments after ``git -C root``.

    Returns
    -------
    str
        The command's standard output.

    Raises
    ------
    RatchetInputError
        If Git cannot run, times out or reports failure.
    """
    env = os.environ.copy()
    for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY"):
        env.pop(name, None)
    try:
        result = subprocess.run(
            ["git", "-C", str(root), *arguments],
            capture_output=True,
            check=False,
            env=env,
            timeout=_GIT_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RatchetInputError(f"git could not run: {exc}") from exc
    if result.returncode != 0:
        message = result.stderr.decode("utf-8", errors="replace").strip()
        raise RatchetInputError(message or f"git exited {result.returncode}")
    return result.stdout.decode("utf-8")


def resolve_base(root: Path, base: str) -> str:
    """Return the full object name of the trusted base commit.

    Parameters
    ----------
    root : Path
        Working tree of the repository.
    base : str
        Revision named by the caller; empty or all zeros means the first parent.

    Returns
    -------
    str
        The base commit's full object name.

    Raises
    ------
    RatchetInputError
        If the revision does not name a commit.
    """
    revision = "HEAD^" if base in ("", NULL_REVISION) else base
    try:
        return _git(root, "rev-parse", "--verify", "--quiet", f"{revision}^{{commit}}").strip()
    except RatchetInputError as exc:
        raise RatchetInputError(f"base revision {revision!r} is not a commit ({exc})") from exc


def _parse_inventory(text: str, origin: str) -> dict[str, list[str]]:
    """Return the lists of one inventory document, each entry as a stable string.

    Parameters
    ----------
    text : str
        The inventory JSON.
    origin : str
        Where the document came from, for messages.

    Returns
    -------
    dict of str to list of str
        For each kind, its entries; object entries are rendered as sorted-key JSON.

    Raises
    ------
    RatchetInputError
        If the document is not a JSON object, or a kind is missing, not a list, or holds
        an entry that is neither a string nor an object.
    """
    try:
        document = json.loads(text)
    except json.JSONDecodeError as exc:
        raise RatchetInputError(f"{origin} is not valid JSON: {exc}") from exc
    if not isinstance(document, dict):
        raise RatchetInputError(f"{origin} is not a JSON object")
    parsed: dict[str, list[str]] = {}
    for kind in KINDS:
        entries = document.get(kind)
        if not isinstance(entries, list):
            raise RatchetInputError(f"{origin} has no list {kind!r}")
        rendered: list[str] = []
        for entry in entries:
            if isinstance(entry, str):
                rendered.append(entry)
            elif isinstance(entry, dict):
                rendered.append(json.dumps(entry, sort_keys=True))
            else:
                raise RatchetInputError(f"{origin} {kind!r} holds a {type(entry).__name__}")
        parsed[kind] = rendered
    return parsed


def _base_file(root: Path, commit: str, path: str) -> str:
    """Return a file's text at the base commit.

    Raises
    ------
    RatchetInputError
        If the base commit has no such file.
    """
    try:
        return _git(root, "show", f"{commit}:{path}")
    except RatchetInputError as exc:
        raise RatchetInputError(f"base {commit[:12]} has no {path} ({exc})") from exc


def _candidate_file(root: Path, path: str) -> str:
    """Return a file's text in the working tree.

    Raises
    ------
    RatchetInputError
        If the working tree has no such file.
    """
    target = root / path
    if not target.is_file():
        raise RatchetInputError(f"the working tree has no {path}")
    return target.read_text(encoding="utf-8")


def _coverage_settings(text: str, origin: str) -> tuple[list[str], list[str]]:
    """Return the ``exclude_lines`` and run ``omit`` lists of a ``pyproject.toml``.

    Raises
    ------
    RatchetInputError
        If the document is not TOML or either list is missing or not a list of strings.
    """
    try:
        document: dict[str, Any] = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise RatchetInputError(f"{origin} is not valid TOML: {exc}") from exc
    coverage = document.get("tool", {}).get("coverage", {})
    exclude = coverage.get("report", {}).get("exclude_lines")
    omit = coverage.get("run", {}).get("omit")
    for name, value in (("exclude_lines", exclude), ("omit", omit)):
        if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
            raise RatchetInputError(f"{origin} has no string list {name!r}")
    return list(exclude), list(omit)


def added_inventory_entries(
    base: dict[str, list[str]], candidate: dict[str, list[str]]
) -> list[str]:
    """Return a finding for every inventory entry the candidate records and the base does not.

    Parameters
    ----------
    base : dict of str to list of str
        The base inventory lists.
    candidate : dict of str to list of str
        The candidate inventory lists.

    Returns
    -------
    list of str
        One message per added entry, in inventory order.
    """
    findings: list[str] = []
    for kind in KINDS:
        known = set(base[kind])
        findings.extend(
            f"inventory: added {kind} entry {entry}"
            for entry in candidate[kind]
            if entry not in known
        )
    return findings


def added_lines(root: Path, commit: str) -> dict[str, list[int]]:
    """Return the added line numbers of each changed tracked ``src`` Python file.

    Parameters
    ----------
    root : Path
        Working tree of the repository.
    commit : str
        Full object name of the base commit.

    Returns
    -------
    dict of str to list of int
        Repository-relative path to the candidate's added line numbers, for every
        ``.py`` file under ``src`` that has added lines.
    """
    diff = _git(
        root, "diff", "-U0", "--no-color", "--no-ext-diff", "--no-renames", commit, "--", SOURCE
    )
    changed: dict[str, list[int]] = {}
    path: str | None = None
    for line in diff.splitlines():
        if line.startswith("+++ "):
            target = line[4:]
            path = target[2:] if target.startswith("b/") and target.endswith(".py") else None
            continue
        found = HUNK.match(line)
        if found is None or path is None:
            continue
        start, count = int(found.group(1)), int(found.group(2) or "1")
        if count:
            changed.setdefault(path, []).extend(range(start, start + count))
    return changed


def tracked_sources(root: Path) -> list[str]:
    """Return the tracked ``.py`` files under ``src`` in the candidate.

    Parameters
    ----------
    root : Path
        Working tree of the repository.

    Returns
    -------
    list of str
        Repository-relative POSIX paths, sorted.
    """
    listed = _git(root, "ls-files", "-z", "--", SOURCE)
    return sorted(path for path in listed.split("\0") if path.endswith(".py"))


def excluded_code(
    root: Path,
    commit: str,
    changed: dict[str, list[int]],
    exclude_lines: list[str],
    omit: list[str],
    base_omit: list[str],
) -> list[str]:
    """Return a finding for every added excluded statement and every newly omitted file.

    Parameters
    ----------
    root : Path
        Working tree of the repository.
    commit : str
        Full object name of the base commit, for messages.
    changed : dict of str to list of int
        Added line numbers per changed ``src`` Python file.
    exclude_lines : list of str
        The candidate's ``exclude_lines`` patterns.
    omit : list of str
        The candidate's run ``omit`` globs.
    base_omit : list of str
        The base's run ``omit`` globs.

    Returns
    -------
    list of str
        One message per added excluded statement, per changed omitted file and per newly
        omitted file.

    Raises
    ------
    RatchetInputError
        If a changed file is not Python that coverage parses.
    """
    anchor = root.resolve()
    candidate_glob = GlobMatcher(omit, "omit")
    base_glob = GlobMatcher(base_omit, "omit")
    findings: list[str] = []
    for path in tracked_sources(root):
        absolute = str(anchor / path)
        if candidate_glob.match(absolute) and not base_glob.match(absolute):
            findings.append(
                f"omit: {path} is omitted by the candidate's globs, not by base {commit[:12]}"
            )
    pattern = join_regex(exclude_lines)
    for path, lines in sorted(changed.items()):
        if candidate_glob.match(str(anchor / path)):
            findings.append(f"omit: {path} has {len(lines)} added line(s) in an omitted file")
            continue
        text = _candidate_file(root, path)
        parser = PythonParser(text=text, filename=path, exclude=pattern)
        try:
            parser.parse_source()
        except NotPython as exc:
            raise RatchetInputError(f"coverage cannot parse {path}: {exc}") from exc
        statements = parser.raw_statements
        source = text.splitlines()
        for number in lines:
            # An added line is excluded code when the statement it belongs to starts in the
            # excluded region: this also covers a new interior line of an existing
            # multi-line statement, which coverage records only at the statement's first line.
            first = parser.first_line(number)
            if first in parser.excluded and first in statements:
                code = source[number - 1].strip() if number <= len(source) else ""
                findings.append(f"excluded: {path}:{number} adds excluded code: {code}")
    return findings


def main(argv: Sequence[str] | None = None, root: Path | None = None) -> int:
    """Check the working tree against a trusted base revision.

    Parameters
    ----------
    argv : sequence of str, optional
        Command-line arguments; ``sys.argv[1:]`` when omitted.
    root : Path, optional
        Working tree of the repository; ``--root`` or this file's repository when omitted.

    Returns
    -------
    int
        0 when nothing was added, 1 when an exclusion was added, 2 for unusable input.
    """
    parser = argparse.ArgumentParser(prog="coverage_exclusion_ratchet", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="compare the working tree with a base revision")
    check.add_argument("--base", required=True, help="trusted base revision; empty or zeros: HEAD^")
    check.add_argument("--root", type=Path, help="working tree; default: this file's repository")
    arguments = parser.parse_args(argv)
    tree = root or arguments.root or Path(__file__).resolve().parents[1]
    try:
        commit = resolve_base(tree, arguments.base)
        base = _parse_inventory(_base_file(tree, commit, INVENTORY), f"base {INVENTORY}")
        candidate = _parse_inventory(_candidate_file(tree, INVENTORY), f"candidate {INVENTORY}")
        _, base_omit = _coverage_settings(_base_file(tree, commit, PYPROJECT), f"base {PYPROJECT}")
        exclude, omit = _coverage_settings(
            _candidate_file(tree, PYPROJECT), f"candidate {PYPROJECT}"
        )
        findings = added_inventory_entries(base, candidate)
        findings += excluded_code(tree, commit, added_lines(tree, commit), exclude, omit, base_omit)
    except RatchetInputError as exc:
        print(f"coverage exclusion ratchet: {exc}", file=sys.stderr)
        return 2
    for finding in findings:
        print(f"coverage exclusion ratchet: {finding}")
    if findings:
        print(
            f"coverage exclusion ratchet: {len(findings)} exclusion(s) added against base "
            f"{commit[:12]}; remove them or reach the code with real tests "
            "(Tier 0: exclusions only shrink)"
        )
        return 1
    counts = ", ".join(f"{kind} {len(base[kind])}->{len(candidate[kind])}" for kind in KINDS)
    print(f"coverage exclusion ratchet: nothing added against base {commit[:12]} ({counts})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
