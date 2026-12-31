# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Focused coverage gates of the hosted test shards

"""Run the focused coverage gates that a hosted test shard carries.

A focused gate measures a few source files with their own tests, apart from the union
of the whole suite, and wants every statement and branch of them. ``focused_coverage.toml``
lists the gates. Each one runs in processes of its own with data files of its own. A red
gate does not stop the gates behind it, so one run names every red gate of the shard.

Examples
--------
``python tools/focused_coverage.py --shard 3 --shard-count 8 --work /tmp/focused`` runs the
gates of the third shard. Without ``--shard`` the table is only checked.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import os
from pathlib import Path
import re
import subprocess
import sys
import tomllib
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
TABLE = Path(__file__).with_suffix(".toml")
_INPUTS = Path(__file__).with_name("coverage_inputs.py")
_TEXTS = ("name", "settings")
_LISTS = ("tests", "sources", "options")


@dataclass(frozen=True)
class Gate:
    """One row of the table.

    Attributes
    ----------
    name : str
        What the gate measures; unique in the table.
    shard : int
        Number of the hosted shard that runs it, from one.
    tests : tuple[str, ...]
        Test files, folders, patterns or single cases, relative to the repository.
    sources : tuple[str, ...], default=()
        Patterns of the measured source files. Empty when ``settings`` names them.
    settings : str, default=""
        Coverage settings file, or an empty text for a plain branch measurement of
        ``sources`` that reads no settings and so leaves nothing out.
    options : tuple[str, ...], default=()
        Further arguments for pytest, for example a stricter filter of warnings.
    """

    name: str
    shard: int
    tests: tuple[str, ...]
    sources: tuple[str, ...] = ()
    settings: str = ""
    options: tuple[str, ...] = ()

    @property
    def folder(self) -> str:
        """Name of the folder that holds the data of the gate."""
        return re.sub(r"[^a-z0-9]+", "-", self.name.lower()).strip("-")

    def selection(self, root: Path) -> list[str]:
        """List the test arguments of the gate with every pattern resolved.

        Parameters
        ----------
        root : Path
            Repository root.

        Returns
        -------
        list[str]
            Arguments for pytest. A pattern without a match gives nothing.
        """
        chosen = []
        for test in self.tests:
            path, separator, case = test.partition("::")
            found = sorted(str(match.relative_to(root)) for match in root.glob(path))
            chosen += [match + separator + case for match in found]
        return chosen


def _gate(row: Mapping[str, Any]) -> Gate:
    """Make one gate of a row and refuse a value of another kind.

    Parameters
    ----------
    row : Mapping[str, Any]
        Keys and values of one ``[[gate]]``.

    Returns
    -------
    Gate
        The gate, with its lists as tuples.

    Raises
    ------
    TypeError
        The row has an unknown key, misses one, or holds a value of another kind.
    """
    for key in _TEXTS:
        if not isinstance(row.get(key, ""), str):
            raise TypeError(f"{key} is no text")
    for key in _LISTS:
        values = row.get(key, [])
        if not isinstance(values, list) or any(type(value) is not str for value in values):
            raise TypeError(f"{key} is no list of texts")
    if type(row.get("shard")) is not int:
        raise TypeError("shard is no whole number")
    fields: dict[str, Any] = {
        key: tuple(value) if isinstance(value, list) else value for key, value in row.items()
    }
    return Gate(**fields)


def read_table(table: Path = TABLE) -> list[Gate]:
    """Read the gates of a table.

    Parameters
    ----------
    table : Path, default=TABLE
        TOML file with one ``[[gate]]`` for each gate.

    Returns
    -------
    list[Gate]
        The gates in the order of the file.

    Raises
    ------
    ValueError
        A row has an unknown key, misses one, or holds a value of another kind.
    """
    rows: list[dict[str, Any]] = tomllib.loads(table.read_text(encoding="utf-8")).get("gate", [])
    gates = []
    for row in rows:
        try:
            gates.append(_gate(row))
        except TypeError as error:
            raise ValueError(f"{table.name}, gate {row.get('name')!r}: {error}") from None
    return gates


def table_problems(gates: Sequence[Gate], shard_count: int, root: Path = ROOT) -> list[str]:
    """Name every row that cannot measure what it says.

    Parameters
    ----------
    gates : Sequence[Gate]
        Rows of the table.
    shard_count : int
        Number of hosted shards.
    root : Path, default=ROOT
        Repository root.

    Returns
    -------
    list[str]
        One line for each problem; empty for a sound table.
    """
    problems = [] if gates else ["the table holds no gate"]
    problems += [
        f"{count} rows share the folder {folder}"
        for folder, count in Counter(gate.folder for gate in gates).items()
        if count > 1
    ]
    for gate in gates:
        if not 1 <= gate.shard <= shard_count:
            problems.append(f"{gate.name}: there is no shard {gate.shard} among {shard_count}")
        if not gate.tests:
            problems.append(f"{gate.name}: names no test")
        if not gate.sources and not gate.settings:
            problems.append(f"{gate.name}: names neither sources nor settings")
        if gate.settings and not (root / gate.settings).is_file():
            problems.append(f"{gate.name}: {gate.settings} is missing")
        for path in (*(test.partition("::")[0] for test in gate.tests), *gate.sources):
            if not any(root.glob(path)):
                problems.append(f"{gate.name}: nothing matches {path}")
    return problems


def run_gate(gate: Gate, work: Path, root: Path = ROOT) -> list[str]:
    """Run the tests of one gate and measure its sources.

    Parameters
    ----------
    gate : Gate
        Row of the table.
    work : Path
        Folder for the data of this gate; it is made when it is missing.
    root : Path, default=ROOT
        Repository root, where the commands run.

    Returns
    -------
    list[str]
        What went wrong: the tests, the measurement, both or nothing.
    """
    work.mkdir(parents=True, exist_ok=True)
    include = [f"--include={','.join(gate.sources)}"] if gate.sources else []
    # A settings file says itself what is measured, and coverage takes no sources beside it.
    measured = [] if gate.settings else ["--branch", *include]
    environment = os.environ | {
        "COVERAGE_FILE": str(work / ".coverage"),
        "COVERAGE_RCFILE": str(root / gate.settings) if gate.settings else os.devnull,
    }

    def succeeds(*arguments: str) -> bool:
        command = [sys.executable, *arguments]
        return subprocess.run(command, cwd=root, env=environment, check=False).returncode == 0

    red = []
    tests = ["-m", "pytest", "-q", *gate.options, *gate.selection(root)]
    if not succeeds("-m", "coverage", "run", *measured, *tests):
        red.append("its tests are red")
    if any(work.glob(".coverage.*")):
        if not succeeds(str(_INPUTS), "--parallel", environment["COVERAGE_FILE"]):
            red.append("one of its data files cannot be read")
        if not succeeds("-m", "coverage", "combine"):
            red.append("its data files could not be joined")
    if not succeeds("-m", "coverage", "report", *include, "--fail-under=100", "--show-missing"):
        red.append("its sources are not measured in full")
    return red


def main(argv: Sequence[str] | None = None) -> int:
    """Check the table and run the gates of one shard.

    Parameters
    ----------
    argv : Sequence[str] | None, default=None
        Command-line arguments; the process arguments by default.

    Returns
    -------
    int
        Zero when the table is sound and every gate of the shard is green.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=int, help="run the gates of this shard")
    parser.add_argument("--shard-count", type=int, required=True)
    parser.add_argument("--work", type=Path, help="folder for the data files")
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    if (args.shard is None) != (args.work is None):
        parser.error("--shard and --work belong together")
    try:
        gates = read_table(args.table)
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    problems = table_problems(gates, args.shard_count, args.root)
    if args.shard is None or problems:
        for problem in problems:
            print(problem, file=sys.stderr)
        print(f"{len(gates)} focused gates, {len(problems)} problems in the table")
        return int(bool(problems))
    chosen = [gate for gate in gates if gate.shard == args.shard]
    red = 0
    for gate in chosen:
        print(f"::group::{gate.name}", flush=True)
        reasons = run_gate(gate, args.work.resolve() / gate.folder, args.root)
        print("::endgroup::", flush=True)
        if reasons:
            red += 1
            print(f"::error title=Focused coverage::{gate.name}: {', '.join(reasons)}", flush=True)
    print(f"{len(chosen)} focused gates in shard {args.shard}, {red} red")
    return int(red > 0)


if __name__ == "__main__":
    raise SystemExit(main())
