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
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import tomllib

FLOORS = Path("tools/rust_coverage.toml")
EVOLUTION_BINDING = "crates/evo_substrate_core:python"
ENGINE_KEYS = ("engine:avx2", "engine:avx512")


def engine_key(cpuinfo: str) -> str:
    """Select the measured dispatch profile shared by all Linux processors.

    Parameters
    ----------
    cpuinfo : str
        Linux processor blocks with model names and flags.

    Returns
    -------
    str
        Engine record name for the supported dispatch paths.

    Raises
    ------
    ValueError
        When the common flags are insufficient or dispatch could vary by core.
    """
    blocks = re.split(r"\n(?:[ \t]*\n)+|\n(?=processor[ \t]*:)", cpuinfo.strip())
    models = set()
    flags: list[set[str]] = []
    for block in blocks:
        model = "unknown processor"
        features = []
        for line in block.splitlines():
            key, _, value = line.partition(":")
            if key.strip() == "model name":
                model = value.strip()
            elif key.strip() == "flags":
                features.append(set(value.split()))
        models.add(model)
        if len(features) > 1:
            raise ValueError(f"Ambiguous flags for {model}")
        flags.append(features[0] if features else set())

    common = set.intersection(*flags)
    wide = {"avx512f", "avx512bw", "avx512_vpopcntdq"}
    required = {"avx2", "fma", "popcnt"}
    if any(wide & features for features in flags):
        required.update(wide)
    missing = required - common
    if missing:
        raise ValueError(
            f"Unsupported engine CPU {', '.join(sorted(models))}: "
            f"missing common flags {', '.join(sorted(missing))}"
        )
    return "engine:avx512" if wide <= common else "engine:avx2"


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


def evolution_binding_report(report: Path) -> None:
    """Measure the actual library that Python opens, separately from Cargo tests.

    Parameters
    ----------
    report : Path
        Output JSON in a new temporary directory. Build products and raw
        profiles occupy separate subdirectories so an earlier run cannot count.
    """
    build = report.parent / "build"
    profiles = report.parent / "profiles"
    profiles.mkdir()
    manifest = "crates/evo_substrate_core/Cargo.toml"
    library = build / "debug/libevo_substrate_core.so"
    cargo = ["cargo", "+nightly-2026-12-06"]
    subprocess.run(
        [
            *cargo,
            "rustc",
            "--lib",
            "--locked",
            "--manifest-path",
            manifest,
            "--target-dir",
            str(build),
            "--",
            "-C",
            "instrument-coverage",
        ],
        env={**os.environ, "PYO3_PYTHON": sys.executable},
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "tests/test_evo_substrate/test_native_binding_contract.py",
            str(library),
        ],
        env={**os.environ, "LLVM_PROFILE_FILE": str(profiles / "evo_substrate_core-%p-%m.profraw")},
        check=True,
    )
    subprocess.run(
        [
            *cargo,
            "llvm-cov",
            "report",
            "--manifest-path",
            manifest,
            "--json",
            "--summary-only",
            "--object",
            str(library),
            "--output-path",
            str(report),
        ],
        env={**os.environ, "CARGO_LLVM_COV_TARGET_DIR": str(profiles)},
        check=True,
    )


def measure(key: str) -> tuple[int, int]:
    """Run one locked test cohort in a clean coverage profile.

    Parameters
    ----------
    key : str
        Crate path, optionally followed by a colon and a test target or binding profile.

    Returns
    -------
    tuple[int, int]
        Covered and total source lines from a freshly generated LLVM report.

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
        if key == EVOLUTION_BINDING:
            evolution_binding_report(report)
        else:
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
    return covered, total


def valid_ledger(
    current: dict[str, Fraction], recorded: dict[str, list[int]], base: Path | None
) -> bool:
    """Check both engine profiles and every floor before selecting a suite.

    Parameters
    ----------
    current : dict[str, Fraction]
        Exact fractions in the current ledger.
    recorded : dict[str, list[int]]
        Original counts before fraction reduction.
    base : Path | None
        Previous ledger for regression checks, when available.

    Returns
    -------
    bool
        Whether the ledger keeps every floor and counts the same engine lines.
    """
    if base:
        previous = floors(base.read_text(encoding="utf-8"))
        for key, minimum in previous.items():
            if key not in current or current[key] < minimum:
                print(f"Removed or reduced Rust coverage floor for {key}")
                return False
    engine = {key for key in current if key.partition(":")[0] == "engine"}
    if engine != set(ENGINE_KEYS):
        print(f"Expected exactly {', '.join(ENGINE_KEYS)} for engine coverage")
        return False
    if len({recorded[key][1] for key in engine}) != 1:
        print("Both engine profiles must count the same total source lines")
        return False
    return True


def parse_args() -> argparse.Namespace:
    """Read the suite and restrict processor inspection to the engine.

    Returns
    -------
    argparse.Namespace
        Validated command line arguments.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("engine", "standalone"))
    parser.add_argument("--base", type=Path)
    parser.add_argument(
        "--inspect-cpuinfo",
        type=Path,
        metavar="FILE",
        help="Validate the ledger and show the engine record for FILE without running Cargo.",
    )
    args = parser.parse_args()
    if args.inspect_cpuinfo and args.suite != "engine":
        parser.error("--inspect-cpuinfo requires engine")
    return args


def main() -> int:
    """Require all prior floors and measure each crate assigned to this runner.

    Returns
    -------
    int
        Zero on success, one for a dropped floor or an unrecorded measurement.
    """
    args = parse_args()
    text = FLOORS.read_text(encoding="utf-8")
    current = floors(text)
    recorded = tomllib.loads(text)
    if not valid_ledger(current, recorded, args.base):
        return 1
    selected = [key for key in current if key not in ENGINE_KEYS]
    if args.suite == "engine":
        source = args.inspect_cpuinfo or Path("/proc/cpuinfo")
        try:
            profile = engine_key(source.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            print(error)
            return 1
        print(f"Rust coverage profile: {profile}", flush=True)
        if args.inspect_cpuinfo:
            return 0
        selected = [profile]
    if not selected:
        print(f"No Rust coverage targets for {args.suite}")
        return 1
    failed = False
    for key in selected:
        counts = measure("engine" if key in ENGINE_KEYS else key)
        actual = Fraction(*counts)
        if actual < current[key]:
            print(f"{key} fell below {current[key]}")
            failed = True
        elif key in ENGINE_KEYS and list(counts) != recorded[key]:
            failed = True
            print(f"{key} counts changed. Verify and record the new counts in {FLOORS}.")
        elif actual > current[key]:
            failed = True
            print(f"{key} improved. Record the higher counts in {FLOORS}.")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
