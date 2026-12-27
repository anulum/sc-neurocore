# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the paths and names on the module reference page

"""The module reference names modules, tests, crates and classes that the repository has."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest
import tomllib
from tests.shipped_modules_support import shipped_module_paths


ROOT = Path(__file__).resolve().parents[1]
PAGE = (ROOT / "docs/MODULE_INTEGRATION.md").read_text(encoding="utf-8")
SECTIONS = [part for part in re.split(r"(?m)^### ", PAGE)[1:] if "**Source:**" in part]


def classes(folder: Path) -> set[str]:
    """Return the names of all classes in the Python files of a folder."""
    modules = [path for path in shipped_module_paths(ROOT / "src") if path.is_relative_to(folder)]
    trees = [ast.parse(path.read_text(encoding="utf-8")) for path in modules]
    return {node.name for tree in trees for node in tree.body if isinstance(node, ast.ClassDef)}


@pytest.mark.parametrize("section", SECTIONS, ids=lambda text: text.split("\n")[0])
def test_a_module_offers_the_classes_that_the_page_names(section: str) -> None:
    """Every class behind "Start with" stands in the package that the entry gives as its source."""
    package = re.search(r"`(src/sc_neurocore/\w+/)`", section)
    assert package is not None
    named = set(re.findall(r"`(\w+)`", section.split("**Start with:**")[1].split("\n\n")[0]))
    assert named
    assert named - classes(ROOT / package.group(1)) == set()


def test_every_path_exists() -> None:
    """The page gives no folder or file that is not there."""
    paths = re.findall(r"`((?:src|tests|crates|engine)/[^`\s]*)`", PAGE)
    assert len(paths) > 40
    assert [path for path in paths if not (ROOT / path).exists()] == []


def test_every_crate_is_listed() -> None:
    """The table names each crate, and the engine is the only member of the workspace."""
    crates = {path.parent.name for path in ROOT.glob("crates/*/Cargo.toml")}
    assert set(re.findall(r"(?m)^\| `crates/(\w+)/`", PAGE)) == crates
    workspace = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))["workspace"]
    assert workspace["members"] == ["engine"]
