# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Rust source line coverage

"""Measure covered Rust source lines and protect each recorded ratio independently."""

from __future__ import annotations

import argparse
from fractions import Fraction
import json
from pathlib import Path
import subprocess
import tempfile
import tomllib

FLOORS = Path("tools/rust_coverage.toml")


def floors(text: str) -> dict[str, Fraction]:
    """Read positive covered/total line counts without rounding percentages.

    Parameters
    ----------
    text : str
        TOML keyed by crate directory and optional test target.

    Returns
    -------
    dict[str, Fraction]
        Exact minimum covered fraction for each test command.

    Raises
    ------
    ValueError
        If any count pair is invalid or the input is empty.
    """
    result = {}
    for key, pair in tomllib.loads(text).items():
        if not (
            isinstance(pair, list)
            and len(pair) == 2
            and all(type(number) is int for number in pair)
            and 0 < pair[0] <= pair[1]
        ):
            raise ValueError(f"Invalid covered and total counts for {key}")
        result[key] = Fraction(*pair)
    if not result:
        raise ValueError("No Rust line counts")
    return result


def measure(key: str) -> Fraction:
    """Run one locked test cohort in a clean coverage profile.

    Parameters
    ----------
    key : str
        Crate path, optionally followed by a colon and a test target.

    Returns
    -------
    Fraction
        Measured source line ratio from a freshly generated LLVM report.

    Raises
    ------
    ValueError
        If the reported counts are empty or inconsistent.
    """
    directory, _, target = key.partition(":")
    selection = ["--lib", "--tests"] if directory != "tools/rustdoc_symbols" else ["--tests"]
    if target:
        selection = ["--lib"] if target == "lib" else ["--test", target]
    # The learning crate exercises the production shader on an explicit software adapter.
    harness = ["--", "--include-ignored"] if directory == "crates/autonomous_learning" else []
    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp) / "lines.json"
        subprocess.run(
            [
                "cargo",
                "+nightly-2026-12-06",
                "llvm-cov",
                "--locked",
                "--manifest-path",
                f"{directory}/Cargo.toml",
                *selection,
                "--json",
                "--summary-only",
                "--output-path",
                str(report),
                *harness,
            ],
            check=True,
        )
        (data,) = json.loads(report.read_bytes())["data"]
    lines = data["totals"]["lines"]
    covered, total = lines["covered"], lines["count"]
    if not data["files"] or not 0 < covered <= total:
        raise ValueError(f"No valid source coverage for {key}")
    print(f"{key}: {covered}/{total} lines ({100 * covered / total:.5f}%)", flush=True)
    for source in data["files"]:
        counts = source["summary"]["lines"]
        if counts["covered"] < counts["count"]:
            path = Path(source["filename"]).resolve().relative_to(Path.cwd())
            print(f"{path}: {counts['count'] - counts['covered']} uncovered lines")
    return Fraction(covered, total)


def main() -> int:
    """Require all prior floors and measure each crate assigned to this runner.

    Returns
    -------
    int
        Zero on success, one for a dropped floor or an unrecorded measurement.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("engine", "standalone"))
    parser.add_argument("--base", type=Path)
    args = parser.parse_args()
    current = floors(FLOORS.read_text(encoding="utf-8"))
    if args.base:
        previous = floors(args.base.read_text(encoding="utf-8"))
        for key, minimum in previous.items():
            if key not in current or current[key] < minimum:
                print(f"Removed or reduced Rust coverage floor for {key}")
                return 1
    selected = [
        key for key in current if (key.partition(":")[0] == "engine") == (args.suite == "engine")
    ]
    if not selected:
        print(f"No Rust coverage targets for {args.suite}")
        return 1
    failed = False
    for key in selected:
        actual = measure(key)
        if actual < current[key]:
            print(f"{key} fell below {current[key]}")
            failed = True
        elif actual > current[key]:
            failed = True
            print(f"{key} improved. Record the higher counts in {FLOORS}.")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
