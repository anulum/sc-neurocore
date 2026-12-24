#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The complexity of a Python function may fall, never rise

"""Hold every Python function to a recorded cyclomatic complexity.

Ruff measures the complexity (its rule C901) of each function under the scopes below, whatever
``noqa`` comments say. Git names the files: every tracked one is measured, also when an ignore rule of
one clone would hide it, and every new one that no rule ignores. A function may reach ``LIMIT``. One that was above it when the ratchet was
introduced has its own ceiling in ``tools/complexity_ceiling.toml``, and that ceiling only falls:

* a function above its ceiling, or a new function above the limit, is refused;
* a function below its ceiling is refused too, until ``--update`` records the lower figure;
* the ledger itself is compared with the one of an earlier commit, so that editing it cannot raise
  a ceiling. A function that moves to another file or class keeps its ceiling, because the ledger of
  the earlier commit lists the same name with at least the same figure and the new one no longer does.

A measurement that cannot be taken or read stops the check with status 2.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
import tomllib
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from tools.header_year import write_settled

#: The highest complexity a function may have without a ceiling of its own.
LIMIT = 10
#: Directories whose Python files are measured.
SCOPES = ("src/sc_neurocore", "tools", "scripts")
#: The recorded ceilings, relative to the repository root.
LEDGER = "tools/complexity_ceiling.toml"

_MESSAGE = re.compile(r"`(?P<name>[^`]+)` is too complex \((?P<score>\d+) > (?P<limit>\d+)\)")
_HEADER = """\
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Functions above the complexity limit, each with the ceiling it may not exceed

# Written by `python tools/complexity_ratchet.py --update`; a ceiling falls and never rises.
"""


class RatchetError(RuntimeError):
    """Raised when no verdict is possible, so the check must stop."""


def _functions(body: Sequence[ast.stmt], prefix: str) -> Iterator[tuple[str, int]]:
    """Yield the qualified name and the line of every function below these statements."""
    for statement in body:
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            name = f"{prefix}{statement.name}"
            if not isinstance(statement, ast.ClassDef):
                yield name, statement.lineno
            yield from _functions(statement.body, f"{name}.")
            continue
        for field in ("body", "orelse", "finalbody"):
            yield from _functions(getattr(statement, field, []), prefix)
        for part in (*getattr(statement, "handlers", ()), *getattr(statement, "cases", ())):
            yield from _functions(part.body, prefix)


def function_keys(source: str, path: str) -> dict[int, str]:
    """Name every function of a module by its place in the code rather than its line.

    Parameters
    ----------
    source : str
        Text of the module.
    path : str
        Path of the module, relative to the repository root.

    Returns
    -------
    dict[int, str]
        Line of each ``def`` to its key, ``path::Class.method``. A name defined again in the same
        place, as a property's setter is, carries its number: ``path::Class.method#2``.
    """
    seen: dict[str, int] = {}
    keys: dict[int, str] = {}
    for name, line in _functions(ast.parse(source).body, ""):
        seen[name] = seen.get(name, 0) + 1
        keys[line] = f"{path}::{name}" + (f"#{seen[name]}" if seen[name] > 1 else "")
    return keys


def _git(root: Path, *arguments: str) -> str:
    """Run a git command in the repository and return what it prints."""
    done = subprocess.run(
        ["git", *arguments], cwd=root, capture_output=True, text=True, check=False, timeout=120
    )
    if done.returncode != 0:
        raise RatchetError(f"git {arguments[0]} failed: {done.stderr.strip()}")
    return done.stdout


def _sources(root: Path) -> list[str]:
    """List the Python files under the scopes that the repository tracks or would take in."""
    scopes = [scope for scope in SCOPES if (root / scope).is_dir()]
    if not scopes:
        raise RatchetError(f"none of {', '.join(SCOPES)} is a directory of {root}")
    listed = _git(
        root, "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", *scopes
    )
    # A file that was only deleted from the working tree is still in the index.
    present = (name for name in set(listed.split("\0")) if name.endswith(".py"))
    files = sorted(name for name in present if os.path.lexists(root / name))
    if not files:
        raise RatchetError(f"no Python file below {', '.join(scopes)} of {root}")
    return files


def measure(root: Path) -> dict[str, int]:
    """Measure the functions above the limit.

    Parameters
    ----------
    root : Path
        Root of the repository.

    Returns
    -------
    dict[str, int]
        Key of each function above ``LIMIT`` to its complexity.

    Raises
    ------
    RatchetError
        Git named no file, or Ruff could not read every file or reported something other than
        complexities.
    """
    done = subprocess.run(
        [
            *(sys.executable, "-m", "ruff", "check", "--isolated", "--ignore-noqa", "--no-cache"),
            *("--select", "C901", "--config", f"lint.mccabe.max-complexity={LIMIT}"),
            *("--output-format", "json", "--", *_sources(root)),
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
    scores: dict[str, int] = {}
    keys: dict[Path, dict[int, str]] = {}
    for finding in json.loads(done.stdout):
        path = Path(finding["filename"])
        name = path.relative_to(root).as_posix()
        match = _MESSAGE.fullmatch(finding["message"])
        if match is None:
            raise RatchetError(f"{name}: not a complexity: {finding['message']}")
        if path not in keys:
            keys[path] = function_keys(path.read_text(encoding="utf-8"), name)
        # Ruff names the line of the identifier, which is the line of its `def`.
        scores[keys[path][finding["location"]["row"]]] = int(match["score"])
    return scores


def parse_ledger(text: str) -> dict[str, int]:
    """Read the ceilings of a ledger.

    Parameters
    ----------
    text : str
        Content of the ledger.

    Returns
    -------
    dict[str, int]
        Key of each function to its ceiling.

    Raises
    ------
    RatchetError
        The text is not a ledger for this limit, or a ceiling is not a whole number above it.
    """
    try:
        document = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        raise RatchetError(f"{LEDGER} is not TOML: {error}") from error
    ceilings = document.get("ceilings")
    if document.get("max_complexity") != LIMIT or not isinstance(ceilings, dict):
        raise RatchetError(f"{LEDGER} needs max_complexity = {LIMIT} and a [ceilings] table")
    for key, ceiling in ceilings.items():
        if type(ceiling) is not int or ceiling <= LIMIT:
            raise RatchetError(f"{LEDGER}: {key} needs a whole number above {LIMIT}")
    return ceilings


def render_ledger(scores: Mapping[str, int]) -> str:
    """Write the ledger of these complexities.

    Parameters
    ----------
    scores : Mapping[str, int]
        Key of each function above the limit to its complexity.

    Returns
    -------
    str
        Content of the ledger, sorted by key.
    """
    rows = "".join(f"{json.dumps(key)} = {scores[key]}\n" for key in sorted(scores))
    return f"{_HEADER}\nmax_complexity = {LIMIT}\n\n[ceilings]\n{rows}"


def text_at(root: Path, revision: str, path: str) -> str | None:
    """Read a file of an earlier commit.

    Parameters
    ----------
    root : Path
        Root of the repository.
    revision : str
        The commit.
    path : str
        The file, relative to the root.

    Returns
    -------
    str | None
        Its content, or ``None`` when the commit has no such file.

    Raises
    ------
    RatchetError
        Git does not know the commit.
    """
    if not _git(root, "ls-tree", "--name-only", f"{revision}^{{commit}}", "--", path).strip():
        return None
    return _git(root, "show", f"{revision}:{path}")


def raised_ceilings(ceilings: Mapping[str, int], earlier: Mapping[str, int]) -> list[str]:
    """Find the ceilings that rose since an earlier ledger.

    Parameters
    ----------
    ceilings : Mapping[str, int]
        The ceilings now.
    earlier : Mapping[str, int]
        The ceilings of the earlier commit.

    Returns
    -------
    list[str]
        One line for each ceiling that rose or is new. A new one that matches a function of the
        same name that left the ledger, with at least the same figure, is a move and not listed.
    """

    def short(key: str) -> str:
        return key.partition("::")[2].rpartition(".")[2].partition("#")[0]

    left = sorted((earlier[key], short(key)) for key in earlier.keys() - ceilings.keys())
    problems = []
    for key in sorted(ceilings):
        if key in earlier:
            if ceilings[key] > earlier[key]:
                problems.append(f"{key}: the ceiling rose from {earlier[key]} to {ceilings[key]}")
            continue
        origin = next((o for o in left if o[1] == short(key) and o[0] >= ceilings[key]), None)
        if origin is None:
            problems.append(f"{key}: complexity {ceilings[key]}, a new function may have {LIMIT}")
        else:
            left.remove(origin)
    return problems


def differences(ceilings: Mapping[str, int], scores: Mapping[str, int]) -> list[str]:
    """Compare the recorded ceilings with the measured complexities.

    Parameters
    ----------
    ceilings : Mapping[str, int]
        The recorded ceilings.
    scores : Mapping[str, int]
        The measured complexities above the limit.

    Returns
    -------
    list[str]
        One line for each function whose figure is not the recorded one.
    """
    problems = []
    for key in sorted(ceilings.keys() | scores.keys()):
        ceiling, score = ceilings.get(key, LIMIT), scores.get(key, LIMIT)
        if score > ceiling:
            problems.append(f"{key}: complexity {score}, allowed {ceiling}; split the function")
        elif score < ceiling:
            problems.append(f"{key}: below its ceiling {ceiling}; run --update to record it")
    return problems


def main(argv: Sequence[str] | None = None) -> int:
    """Check the working tree against the ledger, or lower the ledger to the measurement.

    Parameters
    ----------
    argv : Sequence[str] | None, default=None
        Command-line arguments; those of the process when omitted.

    Returns
    -------
    int
        0 when every ceiling holds, 1 when one does not, 2 when no verdict is possible.
    """
    parser = argparse.ArgumentParser(description="Hold Python functions to their complexity.")
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="root of the repository")
    parser.add_argument("--base", default="HEAD", help="commit whose ceilings may not be exceeded")
    parser.add_argument("--update", action="store_true", help="record the measured complexities")
    options = parser.parse_args(argv)
    root: Path = options.root.resolve()
    ledger = root / LEDGER
    try:
        scores = measure(root)
        text = text_at(root, options.base, LEDGER)
        earlier = None if text is None else parse_ledger(text)
        ceilings = scores if options.update else parse_ledger(ledger.read_text(encoding="utf-8"))
        problems = raised_ceilings(ceilings, earlier) if earlier is not None else []
        problems += differences(ceilings, scores)
    except (RatchetError, OSError, SyntaxError, subprocess.SubprocessError) as error:
        print(f"complexity-ratchet: no verdict: {error}", file=sys.stderr)
        return 2
    for problem in problems:
        print(f"complexity-ratchet: {problem}", file=sys.stderr)
    if problems:
        return 1
    if options.update:
        write_settled(ledger, render_ledger(scores))
    print(f"complexity-ratchet: {len(scores)} functions above {LIMIT}, none above its ceiling")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
