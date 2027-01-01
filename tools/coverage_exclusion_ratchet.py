# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Coverage exclusion ratchet against a trusted base revision

"""Refuse any coverage exclusion that a trusted base revision does not already have.

Coverage excludes code in three ways: an inline pragma, a line matching an
``exclude_lines`` pattern of ``pyproject.toml`` (with the block it opens), and a file
matching a run ``omit`` glob. The ratchet compares the working tree with a trusted base
revision and fails when the candidate excludes anything the base did not:

* the recorded inventory gains a pragma, licensed pragma, or ``exclude_lines`` entry;
* the configured or recorded ``omit`` list gains a rule. A glob may be replaced by
  pinned repository source paths when the measured scope grows and the inventory
  and configuration agree. Each pinned rule locates one exact ``src/...`` path
  through the checkout prefix in any working directory. A literal rule,
  ``*/.../name.py`` with no other wildcard, that matched exactly one file may be
  respelled as the pin of that file without the scope growing;
* the report ``omit`` list of ``pyproject.toml`` holds a rule that the run ``omit``
  list does not, or its ``exclude_also`` list holds a pattern the base did not have:
  the report must not leave out what the run measures;
* an added line of a tracked ``src`` Python file is an executable statement that
  coverage would exclude: a new pragma, a new pattern match, or new code inside a block
  an existing pattern already excludes;
* an added line falls in a file that an ``omit`` glob excludes; or
* a tracked ``src`` Python file is omitted by the candidate's globs but not by the
  base's.

A pinned rule may be written with the checkout prefix as a variable,
``${SC_NEUROCORE_SOURCE_ROOT-*}/src/.../name.py``. Coverage expands it when it reads the
configuration: with the variable unset the rule is the ``*/src/...`` rule above, in any
working directory; with the variable set to the checkout root the rule is one absolute
path. The ratchet reads such a rule as its ``*/src/...`` form, and refuses any other
variable in an ``omit`` rule. The variable exists because of what a leading wildcard
costs. Coverage compiles every ``omit`` rule into one alternation and tries it on each
source file when a process saves its data, and a rule that starts with a wildcard is
retried from every character of the path: 281 rules, 228 of them literal, took 3.1 s of
each process on 1,965 files, so a child process that only ran ``pass`` took as long to
finish. An absolute path is compared from the first character; with the 228 written so
the same match takes 0.36 s. A wrong value of the variable omits nothing, so the
omitted files are measured and reported: it cannot hide a file.

Removing an exclusion always passes, so exclusions can only shrink towards real full
coverage. The comparison runs with coverage's own parser and glob matcher. CI runs the
copy of this file that the base revision records, so a candidate cannot weaken the
check it is judged by.

One addition passes: a coverage pragma the owner licensed before it was written. Such a
licence is recorded first, in a commit of its own, under ``licences_pending`` of the
inventory: the pragma's file, enclosing function and code digest, the ruling's text and
UTC time and where its record is kept. A candidate whose added ``pragmas`` or ``licensed``
entry, or whose added line excluded by its own pragma, matches a licence of the **base**
inventory is not refused for it. Licences are read only from the base, so a candidate
can never license its own exclusion; it can only consume a licence an earlier, reviewed
commit holds. Each licence admits one pragma: a second added pragma with the same file,
function and code digest is refused, and a pending licence whose code digest matches more
than one line of its function is refused as ambiguous. :func:`pending_licence_problems` holds the inventory's pending licences to
a recorded ruling, refuses one that is already a pragma and one left unconsumed for more
than :data:`PENDING_DAYS` days.

A line added to an omitted file passes the same way: the owner licenses it first, in a
commit of its own, under ``omit_licences_pending``, with the same fields; the code digest is
the SHA-256 of the whole added line without its surrounding whitespace, and the function is
its enclosing function or class, ``<module>`` outside every definition. Such a licence is
also read from the base only, covers exactly that line in that file and function, and must
be removed once the line is written. Every other added line of an omitted file is refused.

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
import ast
import hashlib
import json
import os
import re
import subprocess
import sys
import tomllib
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from coverage.exceptions import NotPython
from coverage.files import GlobMatcher, abs_file
from coverage.misc import join_regex
from coverage.parser import PythonParser

INVENTORY = "tests/fixtures/coverage_exclusions.json"
PYPROJECT = "pyproject.toml"
SOURCE = "src"

#: The inventory lists the ratchet compares, in report order.
LINE_EXCLUSIONS = ("pragmas", "licensed", "exclude_lines")
KINDS = (*LINE_EXCLUSIONS, "omit")

#: Inventory list of owner licences for pragmas not yet written.
PENDING = "licences_pending"
#: Inventory list of owner licences for single lines not yet added to omitted files.
OMIT_PENDING = "omit_licences_pending"
#: The owner name of a line outside every function and class.
MODULE_OWNER = "<module>"
#: The fields of one pending licence, all strings.
LICENCE_FIELDS = ("path", "function", "code_sha256", "ruling", "ruled_at_utc", "record")
#: Days a pending licence may wait before its pragma consumes it.
PENDING_DAYS = 14
#: The written form of a ruling's UTC time.
RULING_TIME = "%Y-%m-%dT%H:%M:%SZ"
SHA256 = re.compile(r"[0-9a-f]{64}")
PRAGMA = re.compile(r"#\s*pragma:\s*no\s*(?:cover|branch)")

#: The object name GitHub sends as ``github.event.before`` for a branch's first push.
NULL_REVISION = "0" * 40

#: A unified-diff hunk header; group 1 is the first new line, group 2 the new count.
HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")
ROOTED_SOURCE_RULE = re.compile(
    r"\*/src/(?:[A-Za-z0-9_.-]+/)*(?:[A-Za-z0-9_.-]+\.py|"
    r"[A-Za-z0-9_.-]*(?:\[[A-Za-z0-9_]+\])?\*\.py|\*)"
)
#: A rule whose only wildcard is the leading directory prefix.
LITERAL_RULE = re.compile(r"\*/(?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_.-]+\.py")
#: The checkout prefix as coverage's configuration variable; unset, it expands to ``*``.
SOURCE_ROOT_PREFIX = "${SC_NEUROCORE_SOURCE_ROOT-*}/"
#: The only rules that may hold a variable: the prefix, then one exact source path.
VARIABLE_RULE = re.compile(
    re.escape(SOURCE_ROOT_PREFIX) + r"src/(?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_.-]+\.py"
)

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


def _document(text: str, origin: str) -> dict[str, Any]:
    """Return an inventory document as a JSON object.

    Parameters
    ----------
    text : str
        The inventory JSON.
    origin : str
        Where the document came from, for messages.

    Returns
    -------
    dict[str, Any]
        The decoded document.

    Raises
    ------
    RatchetInputError
        If the text is not a JSON object.
    """
    try:
        document = json.loads(text)
    except json.JSONDecodeError as exc:
        raise RatchetInputError(f"{origin} is not valid JSON: {exc}") from exc
    if not isinstance(document, dict):
        raise RatchetInputError(f"{origin} is not a JSON object")
    return document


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
    dict[str, list[str]]
        For each kind, its entries; object entries are rendered as sorted-key JSON.

    Raises
    ------
    RatchetInputError
        If the document is not a JSON object, or a kind is missing, not a list, or holds
        an entry that is neither a string nor an object.
    """
    document = _document(text, origin)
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


def _licences(document: Mapping[str, Any], origin: str, key: str) -> list[dict[str, str]]:
    """Return the owner licences an inventory holds under ``key``.

    Parameters
    ----------
    document : Mapping[str, Any]
        The decoded inventory.
    origin : str
        Where the document came from, for messages.
    key : str
        :data:`PENDING` or :data:`OMIT_PENDING`.

    Returns
    -------
    list[dict[str, str]]
        Each licence with exactly the fields of :data:`LICENCE_FIELDS`; empty when the
        inventory has no list under ``key``.

    Raises
    ------
    RatchetInputError
        If the list is not a list, or a licence lacks a field, carries another, holds a
        non-string value, a code digest that is not SHA-256 or a ruling time not written
        as ``YYYY-MM-DDTHH:MM:SSZ``.
    """
    rows = document.get(key, [])
    if not isinstance(rows, list):
        raise RatchetInputError(f"{origin} {key!r} is not a list")
    licences: list[dict[str, str]] = []
    for row in rows:
        if (
            not isinstance(row, dict)
            or sorted(row) != sorted(LICENCE_FIELDS)
            or not all(isinstance(row[field], str) for field in LICENCE_FIELDS)
        ):
            raise RatchetInputError(f"{origin} {key!r} holds a malformed licence")
        if not SHA256.fullmatch(row["code_sha256"]):
            raise RatchetInputError(f"{origin} {key!r} holds a code digest that is not SHA-256")
        try:
            datetime.strptime(row["ruled_at_utc"], RULING_TIME)
        except ValueError as exc:
            raise RatchetInputError(
                f"{origin} {key!r} holds a ruling time not written as {RULING_TIME}"
            ) from exc
        licences.append({field: row[field] for field in LICENCE_FIELDS})
    return licences


def pending_licences(document: Mapping[str, Any], origin: str) -> list[dict[str, str]]:
    """Return the owner licences an inventory holds for pragmas not yet written.

    Parameters
    ----------
    document : Mapping[str, Any]
        The decoded inventory.
    origin : str
        Where the document came from, for messages.

    Returns
    -------
    list[dict[str, str]]
        Each licence of ``licences_pending``, as :func:`_licences` reads it.

    Notes
    -----
    A called function raises ``RatchetInputError`` if a licence cannot be read exactly, as
    :func:`_licences` refuses it.
    """
    return _licences(document, origin, PENDING)


def pending_omit_licences(document: Mapping[str, Any], origin: str) -> list[dict[str, str]]:
    """Return the owner licences an inventory holds for lines not yet added to omitted files.

    Parameters
    ----------
    document : Mapping[str, Any]
        The decoded inventory.
    origin : str
        Where the document came from, for messages.

    Returns
    -------
    list[dict[str, str]]
        Each licence of ``omit_licences_pending``, as :func:`_licences` reads it.

    Notes
    -----
    A called function raises ``RatchetInputError`` if a licence cannot be read exactly, as
    :func:`_licences` refuses it.
    """
    return _licences(document, origin, OMIT_PENDING)


def _line_digest(line: str) -> str:
    """Return the SHA-256 of ``line`` without its surrounding whitespace."""
    return hashlib.sha256(line.strip().encode("utf-8")).hexdigest()


def _licence_entry(path: str, function: str, code_sha256: str) -> str:
    """Return the inventory rendering of the pragma at ``path`` in ``function``."""
    return json.dumps(
        {"path": path, "function": function, "code_sha256": code_sha256}, sort_keys=True
    )


def _written_lines(root: Path, path: str) -> set[str]:
    """Return the licence rendering of every line of the working-tree file ``path``.

    Parameters
    ----------
    root : Path
        Working tree of the repository.
    path : str
        Repository path of a Python file.

    Returns
    -------
    set[str]
        One :func:`_licence_entry` per line, with its enclosing function or class; empty
        when the file is absent.
    """
    target = root / path
    if not target.is_file():
        return set()
    text = target.read_text(encoding="utf-8")
    owners = _owners(text, path)
    return {
        _licence_entry(path, owners.get(number, MODULE_OWNER), _line_digest(line))
        for number, line in enumerate(text.splitlines(), start=1)
    }


def pending_licence_problems(
    document: Mapping[str, Any], now: datetime, root: Path | None = None
) -> list[str]:
    """Return why the pending owner licences of an inventory cannot stand.

    A pending licence names a ruling the inventory records under ``rulings`` and is
    consumed within :data:`PENDING_DAYS` days of its ruling. A pragma licence covers a
    pragma that is not yet in ``pragmas``; a licence for an omitted file covers a line
    that is not yet in that file, which is checked when ``root`` is given. With ``root``
    a pragma licence must also name one line: a code digest that matches more than one
    line of its function, before any pragma on them, could license each of them.

    Parameters
    ----------
    document : Mapping[str, Any]
        The decoded inventory.
    now : datetime
        The current time, timezone-aware.
    root : Path | None, default=None
        Working tree whose files the licences for omitted files are checked against.

    Returns
    -------
    list[str]
        One message per problem, pragma licences first, then in licence order; empty when
        every licence stands.

    Notes
    -----
    A called function raises ``RatchetInputError`` if a licence is malformed, as :func:`_licences`
    refuses it.
    """
    rulings = document.get("rulings", [])
    pragmas = [json.dumps(row, sort_keys=True) for row in document.get("pragmas", [])]
    problems: list[str] = []
    for key, written in ((PENDING, "pragma"), (OMIT_PENDING, "line")):
        for licence in _licences(document, "inventory", key):
            name = f"{licence['path']}:{licence['function']}"
            if licence["ruling"] not in rulings:
                problems.append(f"{name}: its ruling is not recorded under 'rulings'")
            entry = _licence_entry(licence["path"], licence["function"], licence["code_sha256"])
            present = (
                entry in pragmas
                if key == PENDING
                else root is not None and entry in _written_lines(root, licence["path"])
            )
            if present:
                problems.append(
                    f"{name}: the licensed {written} is already written; remove the licence"
                )
            if key == PENDING and root is not None:
                matches = _matching_lines(root, licence)
                if matches > 1:
                    problems.append(
                        f"{name}: its code digest matches {matches} lines of its function;"
                        " license a line that occurs once"
                    )
            ruled = datetime.strptime(licence["ruled_at_utc"], RULING_TIME).replace(tzinfo=UTC)
            if now - ruled > timedelta(days=PENDING_DAYS):
                problems.append(f"{name}: pending for more than {PENDING_DAYS} days")
    return problems


def _matching_lines(root: Path, licence: Mapping[str, str]) -> int:
    """Count the lines of a pragma licence's function whose code has its digest.

    Parameters
    ----------
    root : Path
        Working tree of the repository.
    licence : Mapping[str, str]
        A pragma licence: its ``path``, ``function`` and ``code_sha256``.

    Returns
    -------
    int
        How many lines of the function carry the licensed code, measured before any
        coverage pragma on the line; 0 when the file is absent.
    """
    target = root / licence["path"]
    if not target.is_file():
        return 0
    text = target.read_text(encoding="utf-8")
    owners = _owners(text, licence["path"])
    count = 0
    for number, line in enumerate(text.splitlines(), start=1):
        own = PRAGMA.search(line)
        code = line[: own.start()] if own is not None else line
        if (
            owners.get(number, MODULE_OWNER) == licence["function"]
            and _line_digest(code) == licence["code_sha256"]
        ):
            count += 1
    return count


def _base_file(root: Path, commit: str, path: str) -> str:
    """Return a file's text at the base commit.

    Parameters
    ----------
    root : Path
        Root of the repository.
    commit : str
        The base commit.
    path : str
        Path of the file in the repository.

    Returns
    -------
    str
        The text.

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

    Parameters
    ----------
    root : Path
        Root of the working tree.
    path : str
        Path of the file in the repository.

    Returns
    -------
    str
        The text.

    Raises
    ------
    RatchetInputError
        If the working tree has no such file.
    """
    target = root / path
    if not target.is_file():
        raise RatchetInputError(f"the working tree has no {path}")
    return target.read_text(encoding="utf-8")


def _string_list(value: object, name: str, origin: str, *, required: bool) -> list[str]:
    """Return a configuration value as a list of strings; an absent optional one is empty."""
    if value is None and not required:
        return []
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise RatchetInputError(f"{origin} has no string list {name!r}")
    return list(value)


def _coverage_settings(text: str, origin: str) -> dict[str, list[str]]:
    """Return the exclusion lists of a ``pyproject.toml``.

    Parameters
    ----------
    text : str
        The document.
    origin : str
        Where it came from, for messages.

    Returns
    -------
    dict[str, list[str]]
        ``exclude_lines`` and run ``omit``, which must be present, and the report's
        ``exclude_also`` and ``omit`` under ``report_omit``, which are empty when absent.

    Raises
    ------
    RatchetInputError
        If the document is not TOML, a required list is missing, or a list is not a list
        of strings.
    """
    try:
        document: dict[str, Any] = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise RatchetInputError(f"{origin} is not valid TOML: {exc}") from exc
    coverage = document.get("tool", {}).get("coverage", {})
    report, run = coverage.get("report", {}), coverage.get("run", {})
    return {
        "exclude_lines": _string_list(
            report.get("exclude_lines"), "exclude_lines", origin, required=True
        ),
        "omit": _string_list(run.get("omit"), "omit", origin, required=True),
        "exclude_also": _string_list(
            report.get("exclude_also"), "exclude_also", origin, required=False
        ),
        "report_omit": _string_list(report.get("omit"), "report omit", origin, required=False),
    }


def _portable(rule: str) -> str:
    """Return an ``omit`` rule as coverage reads it with the source-root variable unset."""
    return "*/" + rule[len(SOURCE_ROOT_PREFIX) :] if VARIABLE_RULE.fullmatch(rule) else rule


def _report_findings(
    base: dict[str, list[str]], candidate: dict[str, list[str]], inventory_omit: list[str]
) -> list[str]:
    """Return a finding for each rule the report could use to leave measured code out.

    Parameters
    ----------
    base : dict[str, list[str]]
        The base's exclusion lists.
    candidate : dict[str, list[str]]
        The candidate's exclusion lists.
    inventory_omit : list[str]
        The candidate inventory's ``omit`` rules.

    Returns
    -------
    list[str]
        One message per ``omit`` rule with an unsupported variable, per report ``omit``
        rule absent from the run ``omit`` list, and per added ``exclude_also`` pattern.
    """
    findings = [
        f"omit: rule {rule} holds a variable outside the source-root form"
        for rule in sorted({*candidate["omit"], *candidate["report_omit"], *inventory_omit})
        if "$" in rule and not VARIABLE_RULE.fullmatch(rule)
    ]
    measured = {_portable(rule) for rule in candidate["omit"]}
    findings += [
        f"report omit: entry {rule} is not in run omit"
        for rule in sorted(set(candidate["report_omit"]))
        if _portable(rule) not in measured
    ]
    known = {*base["exclude_lines"], *base["exclude_also"]}
    findings += [
        f"exclude_also: added pattern {pattern}"
        for pattern in sorted(set(candidate["exclude_also"]) - known)
    ]
    return findings


def added_inventory_entries(
    base: dict[str, list[str]],
    candidate: dict[str, list[str]],
    licences: Sequence[Mapping[str, str]] = (),
) -> list[str]:
    """Return a finding for each new pragma or line exclusion in the inventory.

    Parameters
    ----------
    base : dict[str, list[str]]
        The base inventory lists.
    candidate : dict[str, list[str]]
        The candidate inventory lists.
    licences : Sequence[Mapping[str, str]], default=()
        The base's pending owner licences; each admits one added entry naming its pragma
        in each list.

    Returns
    -------
    list[str]
        One message per added entry, in inventory order: an entry is added when the
        candidate holds it more often than the base and the base's licences together.
    """
    licensed = Counter(
        _licence_entry(licence["path"], licence["function"], licence["code_sha256"])
        for licence in licences
    )
    findings: list[str] = []
    for kind in LINE_EXCLUSIONS:
        allowed = Counter(base[kind]) + licensed
        seen: Counter[str] = Counter()
        for entry in candidate[kind]:
            seen[entry] += 1
            if seen[entry] > allowed[entry]:
                findings.append(f"inventory: added {kind} entry {entry}")
    return findings


def _owners(text: str, path: str) -> dict[int, str]:
    """Return the innermost enclosing function or class name of each line of ``text``.

    Parameters
    ----------
    text : str
        Python source that coverage's parser has already accepted.
    path : str
        Its repository path, as the parse's file name.

    Returns
    -------
    dict[int, str]
        Line number to owner name; a line outside every definition is absent.
    """
    owners: dict[int, str] = {}
    for node in ast.walk(ast.parse(text, filename=path)):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for number in range(node.lineno, (node.end_lineno or node.lineno) + 1):
                owners[number] = node.name
    return owners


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
    dict[str, list[int]]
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
    list[str]
        Repository-relative POSIX paths, sorted.
    """
    listed = _git(root, "ls-files", "-z", "--", SOURCE)
    return sorted(path for path in listed.split("\0") if path.endswith(".py"))


def _baseline_sources(root: Path, commit: str) -> set[str]:
    """Read Python source paths present in the trusted Git tree."""
    listing = _git(root, "ls-tree", "-r", "-z", "--name-only", commit, "--", SOURCE)
    return {path for path in listing.split("\0") if path.endswith(".py")}


def _omit_matcher(root: Path, patterns: Sequence[str]) -> GlobMatcher:
    """Match Coverage.py patterns while retaining each rooted path's lexical name."""
    anchored = [str(root / pattern) for pattern in patterns if not pattern.startswith(("*", "?"))]
    return GlobMatcher([*patterns, *anchored, *(abs_file(path) for path in anchored)], "omit")


def _narrows_omitted_sources(
    root: Path, commit: str, base_omit: list[str], omit: list[str], added: set[str]
) -> bool:
    """Prove each new rule matches only old omitted paths and the set shrinks.

    The set may stay equal in one case: every new rule is the pin of one file that a
    literal rule of the base matched alone, and the candidate dropped that rule. That
    respells rules and omits nothing more and nothing less.
    """
    anchor = root.resolve()
    paths = set(tracked_sources(root))
    retained = paths & _baseline_sources(root, commit)
    previous = _omit_matcher(anchor, base_omit)
    candidate = _omit_matcher(anchor, omit)
    formerly_omitted = {
        str(anchor / path) for path in retained if previous.match(str(anchor / path))
    }
    absolute_paths = {str(anchor / path) for path in paths}
    still_omitted = {path for path in absolute_paths if candidate.match(path)}
    dropped_alone = set()
    for old in set(base_omit) - set(omit):
        if LITERAL_RULE.fullmatch(old):
            literal = GlobMatcher([old], "omit")
            alone = [path for path in absolute_paths if literal.match(path)]
            if len(alone) == 1:
                dropped_alone.add(alone[0])
    respelled = True
    for rule in sorted(added):
        if not ROOTED_SOURCE_RULE.fullmatch(rule):
            return False
        portable = GlobMatcher([rule], "omit")
        rooted = GlobMatcher([str(anchor / rule[2:])], "omit")
        matches = {path for path in absolute_paths if portable.match(path)}
        if not matches or not matches <= formerly_omitted:
            return False
        if any(not rooted.match(path) or abs_file(path) != path for path in matches):
            return False
        respelled = respelled and bool(LITERAL_RULE.fullmatch(rule)) and matches <= dropped_alone
    return still_omitted < formerly_omitted or (respelled and still_omitted == formerly_omitted)


def _omit_inventory_findings(
    root: Path,
    commit: str,
    base_inventory: list[str],
    inventory: list[str],
    base_omit: list[str],
    omit: list[str],
) -> list[str]:
    """Reject new omit rules except a verified contraction with matching records."""
    added = (set(inventory) - set(base_inventory)) | (set(omit) - set(base_omit))
    if not added:
        return []
    if (
        set(base_inventory) == set(base_omit)
        and set(inventory) == set(omit)
        and _narrows_omitted_sources(root, commit, base_omit, omit, added)
    ):
        return []
    return [f"inventory: added omit entry {entry}" for entry in sorted(added)]


def excluded_code(
    root: Path,
    commit: str,
    changed: dict[str, list[int]],
    exclude_lines: list[str],
    omit: list[str],
    base_omit: list[str],
    licences: Sequence[Mapping[str, str]] = (),
    omit_licences: Sequence[Mapping[str, str]] = (),
) -> list[str]:
    """Return a finding for every added excluded statement and every newly omitted file.

    Parameters
    ----------
    root : Path
        Working tree of the repository.
    commit : str
        Full object name of the base commit, for messages.
    changed : dict[str, list[int]]
        Added line numbers per changed ``src`` Python file.
    exclude_lines : list[str]
        The candidate's ``exclude_lines`` patterns.
    omit : list[str]
        The candidate's run ``omit`` globs.
    base_omit : list[str]
        The base's run ``omit`` globs.
    licences : Sequence[Mapping[str, str]], default=()
        The base's pending owner licences; an added line excluded by its own pragma whose
        file, enclosing function and code digest match one is not a finding.
    omit_licences : Sequence[Mapping[str, str]], default=()
        The base's pending owner licences for omitted files; an added line of an omitted
        file whose file, enclosing function and line digest match one is not a finding.

    Returns
    -------
    list[str]
        One message per added excluded statement, per changed omitted file with an
        unlicensed added line and per newly omitted file.

    Raises
    ------
    RatchetInputError
        If a changed file is not Python that coverage parses.
    """
    anchor = root.resolve()
    candidate_glob = _omit_matcher(anchor, omit)
    base_glob = _omit_matcher(anchor, base_omit)
    baseline_sources = _baseline_sources(root, commit)
    findings: list[str] = []
    for path in tracked_sources(root):
        absolute = str(anchor / path)
        if candidate_glob.match(absolute) and (
            path not in baseline_sources or not base_glob.match(absolute)
        ):
            findings.append(
                f"omit: {path} is omitted by the candidate's globs, not by base {commit[:12]}"
            )
    pattern = join_regex(exclude_lines)
    licensed = Counter(
        _licence_entry(licence["path"], licence["function"], licence["code_sha256"])
        for licence in licences
    )
    omit_licensed = {
        _licence_entry(licence["path"], licence["function"], licence["code_sha256"])
        for licence in omit_licences
    }
    for path, lines in sorted(changed.items()):
        if candidate_glob.match(str(anchor / path)):
            unlicensed = lines
            if any(licence["path"] == path for licence in omit_licences):
                written = _candidate_file(root, path)
                try:
                    owners = _owners(written, path)
                except SyntaxError as exc:
                    raise RatchetInputError(
                        f"cannot parse licensed omitted file {path}: {exc}"
                    ) from exc
                source = written.splitlines()
                unlicensed = [
                    number
                    for number in lines
                    if _licence_entry(
                        path, owners.get(number, MODULE_OWNER), _line_digest(source[number - 1])
                    )
                    not in omit_licensed
                ]
            if unlicensed:
                findings.append(
                    f"omit: {path} has {len(unlicensed)} added line(s) in an omitted file"
                )
            continue
        text = _candidate_file(root, path)
        parser = PythonParser(text=text, filename=path, exclude=pattern)
        try:
            parser.parse_source()
        except NotPython as exc:
            raise RatchetInputError(f"coverage cannot parse {path}: {exc}") from exc
        statements = parser.raw_statements
        source = text.splitlines()
        owners = _owners(text, path)
        for number in lines:
            # An added line is excluded code when the statement it belongs to starts in the
            # excluded region: this also covers a new interior line of an existing
            # multi-line statement, which coverage records only at the statement's first line.
            first = parser.first_line(number)
            if first in parser.excluded and first in statements:
                line = source[number - 1] if number <= len(source) else ""
                own = PRAGMA.search(line)
                if own is not None:
                    digest = hashlib.sha256(line[: own.start()].strip().encode("utf-8"))
                    owner = owners.get(number, "<module>")
                    key = _licence_entry(path, owner, digest.hexdigest())
                    if licensed[key] > 0:
                        licensed[key] -= 1
                        continue
                findings.append(f"excluded: {path}:{number} adds excluded code: {line.strip()}")
    return findings


def main(argv: Sequence[str] | None = None, root: Path | None = None) -> int:
    """Check the working tree against a trusted base revision.

    Parameters
    ----------
    argv : Sequence[str] | None, default=None
        Command-line arguments; ``sys.argv[1:]`` when omitted.
    root : Path | None, default=None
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
        base_text = _base_file(tree, commit, INVENTORY)
        base = _parse_inventory(base_text, f"base {INVENTORY}")
        # Licences come from the base only: a candidate cannot license its own exclusion.
        base_document = _document(base_text, f"base {INVENTORY}")
        licences = pending_licences(base_document, f"base {INVENTORY}")
        omit_licences = pending_omit_licences(base_document, f"base {INVENTORY}")
        candidate = _parse_inventory(_candidate_file(tree, INVENTORY), f"candidate {INVENTORY}")
        base_settings = _coverage_settings(_base_file(tree, commit, PYPROJECT), f"base {PYPROJECT}")
        settings = _coverage_settings(_candidate_file(tree, PYPROJECT), f"candidate {PYPROJECT}")
        findings = added_inventory_entries(base, candidate, licences)
        findings += _report_findings(base_settings, settings, candidate["omit"])
        # From here an ``omit`` rule is what coverage reads with the source-root variable unset.
        base_omit = [_portable(rule) for rule in base_settings["omit"]]
        omit = [_portable(rule) for rule in settings["omit"]]
        findings += _omit_inventory_findings(
            tree,
            commit,
            [_portable(rule) for rule in base["omit"]],
            [_portable(rule) for rule in candidate["omit"]],
            base_omit,
            omit,
        )
        exclude = [*settings["exclude_lines"], *settings["exclude_also"]]
        findings += excluded_code(
            tree,
            commit,
            added_lines(tree, commit),
            exclude,
            omit,
            base_omit,
            licences,
            omit_licences,
        )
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
    print(
        f"coverage exclusion ratchet: nothing added against base {commit[:12]} ({counts}; "
        f"owner licences pending in the base {len(licences)}, "
        f"for omitted files {len(omit_licences)})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
