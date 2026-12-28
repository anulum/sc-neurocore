# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Validate measurements before combining coverage

"""Check required coverage inputs before a partial merge can hide a lost run."""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Sequence
from pathlib import Path
import sys

from coverage import CoverageData
from coverage.exceptions import CoverageException


def _check_group(files: Iterable[Path], label: str) -> None:
    """Read every trace, allowing idle children only alongside executed code."""
    executed = False
    for path in files:
        try:
            data = CoverageData(basename=str(path), read_only=True)
            data.read()
            if any(data.lines(source) for source in data.measured_files()):
                executed = True
        except (CoverageException, OSError) as error:
            raise ValueError(f"Unreadable coverage input {path}: {error}") from error
    if not executed:
        raise ValueError(f"No executed lines in coverage inputs for {label}")


def _parallel_files(prefix: Path) -> Iterable[Path]:
    """Match the literal data filename plus a suffix, excluding SQLite journals."""
    for path in prefix.parent.iterdir():
        if path.name.startswith(prefix.name + ".") and not path.name.endswith("-journal"):
            yield path


def main(argv: Sequence[str] | None = None) -> int:
    """Validate each file, a group of related files, or parallel runs by prefix.

    Parameters
    ----------
    argv : Sequence[str] | None, default=None
        Arguments without the program name. By default read the command line.

    Returns
    -------
    int
        Zero when every required producer executed code and all inputs opened,
        one when a trace could not be read or a producer contributed nothing.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--each",
        nargs="+",
        type=Path,
        action="extend",
        default=[],
        help="independent files, each required to contain executed lines",
    )
    parser.add_argument(
        "--group",
        nargs="+",
        type=Path,
        action="append",
        default=[],
        help="traces from one producer, repeat for separate producers",
    )
    parser.add_argument(
        "--parallel",
        nargs="+",
        type=Path,
        action="extend",
        default=[],
        help="one required producer per coverage data file prefix",
    )
    args = parser.parse_args(argv)
    if not (args.each or args.group or args.parallel):
        parser.error("specify at least one coverage input")
    try:
        for path in args.each:
            _check_group([path], str(path))
        for group in args.group:
            _check_group(group, str(group[0]))
        for prefix in args.parallel:
            _check_group(_parallel_files(prefix), str(prefix))
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
