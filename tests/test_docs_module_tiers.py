# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Module tiers name what the wheel installs

"""Hold the tables of module tiers to the packages that the build puts into the wheel."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "sc_neurocore"
PAGES = ("docs/architecture/package_architecture.md", "docs/index.md")
ROW = re.compile(r"^\| \*\*(.+?)\*\* \| (.+?) \| (.+?) \|", re.M)


def source_only() -> set[str]:
    """Return the subpackages that the build configuration leaves out of the wheel."""
    configuration = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return {
        item.removeprefix("sc_neurocore.")
        for item in configuration["tool"]["setuptools"]["packages"]["find"]["exclude"]
        if not item.endswith(".*")
    }


def tiers(page: str) -> dict[str, tuple[set[str], str]]:
    """Read the table of tiers from a page.

    Parameters
    ----------
    page : str
        Path of the page below the root of the repository.

    Returns
    -------
    dict[str, tuple[set[str], str]]
        For each tier the subpackages and modules it names, and what it says about the wheel.
    """
    found: dict[str, tuple[set[str], str]] = {}
    for tier, modules, wheel in ROW.findall((ROOT / page).read_text(encoding="utf-8")):
        words = set(re.findall(r"[a-z_]+", re.sub(r"\(.*?\)", "", modules)))
        named = {
            word
            for word in words
            if (PACKAGE / word).is_dir() or (PACKAGE / f"{word}.py").is_file()
        }
        if named:
            found[tier] = (named, wheel)
    return found


@pytest.mark.parametrize("page", PAGES)
def test_a_tier_says_truly_whether_the_wheel_holds_it(page: str) -> None:
    """A tier without the wheel names only excluded packages, and every other tier none of them.

    Parameters
    ----------
    page : str
        Path of the page below the root of the repository.
    """
    left_out = source_only()
    shown: set[str] = set()
    for tier, (named, wheel) in tiers(page).items():
        if wheel in {"No", "Source only"}:
            assert named <= left_out, tier
            shown |= named
        else:
            assert not named & left_out, tier
    assert shown == left_out
