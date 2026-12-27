# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Page of the Rust analysis functions against the source

"""Keep ``docs/api/rust-analysis-engine.md`` in step with ``engine/src/analysis``.

The page names every function that Python can call and says which ones it cannot. It once counted
96 bindings and 22 modules when there were 121 and 23, and placed the causality in Python only.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "engine" / "src" / "analysis"
PAGE = (ROOT / "docs" / "api" / "rust-analysis-engine.md").read_text(encoding="utf-8")
MODULES = re.findall(r"^pub mod (\w+);", (SOURCE / "mod.rs").read_text(encoding="utf-8"), re.M)
LISTED = [name for name in MODULES if name != "statistics"]
BINDINGS = "\n".join(
    path.read_text(encoding="utf-8")
    for path in [SOURCE / "bindings.rs", *sorted((SOURCE / "bindings").glob("*.rs"))]
)
BOUND = {
    name.removeprefix("py_") for name in re.findall(r"#\[pyfunction\][\s\S]*?\bfn (\w+)", BINDINGS)
}


def _section(heading: str) -> str:
    """Return the text of the page from a heading to the next one of its level or above."""
    level = "#" * (len(heading) - len(heading.lstrip("#")))
    return re.split(rf"^#{{2,{len(level)}}} ", PAGE.split(f"\n{heading}\n", 1)[1], flags=re.M)[0]


def _listed(section: str) -> set[str]:
    """Return the function names in the first column of the tables of a section."""
    rows = re.findall(r"^\| (`.+?) \|", section, re.M)
    return {name for row in rows for name in re.findall(r"`(\w+)`", row)}


def _public(module: str) -> set[str]:
    """Return the public functions of a module of the crate."""
    text = (SOURCE / f"{module}.rs").read_text(encoding="utf-8")
    return set(re.findall(r"^pub fn (\w+)", text, re.M))


@pytest.mark.parametrize("module", LISTED)
def test_each_module_lists_its_bound_functions(module: str) -> None:
    """The table of a module holds the public functions that have a binding, and no others."""
    listed = _listed(_section(f"### {module}"))

    assert listed
    assert listed <= _public(module)
    assert listed <= BOUND


def test_every_binding_is_named_once() -> None:
    """Together the tables and the notes on entry points name all bindings."""
    listed = [name for module in LISTED for name in _listed(_section(f"### {module}"))]

    assert len(listed) == len(set(listed))
    assert {*listed, *re.findall(r"`py_(\w+)`", PAGE)} == BOUND


def test_the_functions_without_a_binding_have_none() -> None:
    """The functions listed as Rust only exist in the crate and have no binding."""
    unbound = _listed(_section("## Only in Rust"))

    assert "significance_bootstrap" in unbound
    assert unbound <= set().union(*map(_public, MODULES))
    assert not unbound & BOUND
