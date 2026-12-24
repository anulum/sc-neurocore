# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Cargo line coverage floor integrity

"""Check Rust coverage manifests and exercise regression refusals through the CLI."""

from fractions import Fraction
from pathlib import Path
import subprocess
import sys
import tomllib

import pytest

from tools.rust_coverage import FLOORS, floors

ROOT = Path(__file__).resolve().parents[2]


def test_owned_rust_packages_have_line_floors() -> None:
    """Require every non-fuzz first-party Cargo package, including native subcrates."""
    measured = {key.partition(":")[0] for key in floors((ROOT / FLOORS).read_text())}
    owned = set()
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--", "*Cargo.toml"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    for name in listed.stdout.rstrip("\0").split("\0"):
        if name.startswith("bridge/vendor/"):
            continue
        manifest = ROOT / name
        package = tomllib.loads(manifest.read_text()).get("package")
        if package and not package.get("metadata", {}).get("cargo-fuzz"):
            owned.add(manifest.parent.relative_to(ROOT).as_posix())
    assert measured == owned


@pytest.mark.parametrize(
    "text", ["", "a = 1", "a = [1]", "a = [true, 1]", "a = [0, 1]", "a = [3, 2]"]
)
def test_invalid_counts_are_refused(text: str) -> None:
    """Reject empty reports and values that would create an ineffective floor.

    Parameters
    ----------
    text : str
        Invalid coverage ledger.
    """
    with pytest.raises(ValueError):
        floors(text)


def test_coverage_does_not_round_up() -> None:
    """Distinguish a one-line regression below the printed percentage precision."""
    assert floors("a = [99999999, 100000000]")["a"] == Fraction(99999999, 100000000) < 1


@pytest.mark.parametrize("key", ["engine", "crates/removed"])
def test_cli_refuses_lower_or_missing_floor(tmp_path: Path, key: str) -> None:
    """Protect the previous revision before spending time on the Rust build.

    Parameters
    ----------
    tmp_path : Path
        Isolated checkout containing the altered ledger.
    key : str
        Lowered or missing package in the new revision.
    """
    previous = tmp_path / "previous.toml"
    previous.write_text(f'"{key}" = [9, 10]')
    (tmp_path / FLOORS).parent.mkdir()
    (tmp_path / FLOORS).write_text("engine = [8, 10]")
    result = subprocess.run(
        [sys.executable, str(ROOT / "tools/rust_coverage.py"), "engine", "--base", str(previous)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert f"Removed or reduced Rust coverage floor for {key}" in result.stdout
