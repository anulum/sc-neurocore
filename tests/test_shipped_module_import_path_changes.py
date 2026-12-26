# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Shipped modules that change the interpreter's import path

"""Hold the modules the wheel ships to leaving ``sys.path`` unchanged.

The shipped set is read from the package discovery rules in ``pyproject.toml``;
excluded packages are not shipped and are not checked. A module changes the
import path when it calls a mutating method of ``sys.path``, assigns to it or
to one of its items, under any alias of ``sys``.
"""

from __future__ import annotations

import ast
import tomllib
from collections.abc import Iterator
from fnmatch import fnmatch
from pathlib import Path

from tests.shipped_modules_support import shipped_module_paths

_ROOT = Path(__file__).resolve().parents[1]
_MUTATORS = frozenset({"insert", "append", "extend", "remove", "pop", "clear", "__setitem__"})


def _shipped_modules() -> Iterator[tuple[str, Path]]:
    """Yield the dotted name and file of each module the wheel ships."""
    config = tomllib.loads((_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    excluded = config["tool"]["setuptools"]["packages"]["find"]["exclude"]
    source = _ROOT / "src"
    for path in shipped_module_paths(source):
        parts = path.relative_to(source).with_suffix("").parts
        name = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
        package = ".".join(parts[:-1])
        if not any(fnmatch(package, pattern) or fnmatch(name, pattern) for pattern in excluded):
            yield name, path


def _import_path_changes(source: str) -> list[int]:
    """Return the lines on which the source changes ``sys.path``."""
    tree = ast.parse(source)
    aliases = {"sys"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            aliases.update(item.asname or item.name for item in node.names if item.name == "sys")

    def is_path(node: ast.AST) -> bool:
        """Tell whether the node is ``sys.path`` under one of the aliases."""
        return (
            isinstance(node, ast.Attribute)
            and node.attr == "path"
            and isinstance(node.value, ast.Name)
            and node.value.id in aliases
        )

    lines = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in _MUTATORS and is_path(node.func.value):
                lines.append(node.lineno)
        elif isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                inner = target.value if isinstance(target, ast.Subscript) else target
                if is_path(inner):
                    lines.append(node.lineno)
    return sorted(lines)


def test_the_scanner_finds_each_kind_of_import_path_change() -> None:
    """Calls, assignments and item assignments are found under an alias of ``sys``."""
    source = (
        "import sys as runtime\n"
        "runtime.path.insert(0, 'a')\n"
        "runtime.path += ['b']\n"
        "runtime.path[0] = 'c'\n"
        "runtime.path = []\n"
        "paths = list(runtime.path)\n"
    )
    assert _import_path_changes(source) == [2, 3, 4, 5]


def test_no_shipped_module_changes_the_import_path() -> None:
    """Every shipped module leaves ``sys.path`` as its importer set it."""
    modules = list(_shipped_modules())
    assert any(name == "sc_neurocore.quantum_cognition.gotm_brain" for name, _ in modules)
    assert not any(name.startswith("sc_neurocore.experiments") for name, _ in modules)
    changes = {
        name: lines
        for name, path in modules
        if (lines := _import_path_changes(path.read_text(encoding="utf-8")))
    }
    assert changes == {}
