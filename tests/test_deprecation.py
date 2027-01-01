# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for the @deprecated decorator

"""Tests for the @deprecated decorator."""

from __future__ import annotations

import ast
import tomllib
import warnings
from pathlib import Path

from sc_neurocore.utils.deprecation import deprecated
from tests.shipped_modules_support import shipped_module_paths


def test_function_warns() -> None:
    """Each call of a marked function warns once and names both versions."""

    @deprecated(since="3.10", removal="4.0")
    def old_func() -> int:
        return 42

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        result = old_func()

    assert result == 42
    assert len(w) == 1
    assert issubclass(w[0].category, DeprecationWarning)
    assert "v3.10" in str(w[0].message)
    assert "v4.0" in str(w[0].message)


def test_function_alternative_message() -> None:
    """The warning names what to use instead."""

    @deprecated(since="3.10", removal="4.0", alternative="new_func")
    def old_func() -> int:
        return 1

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        old_func()

    assert "Use new_func instead" in str(w[0].message)


def test_class_warns() -> None:
    """A marked class warns when an instance is made, and the instance is complete."""

    @deprecated(since="3.10", removal="4.0", alternative="NewClass")
    class OldClass:
        def __init__(self, x: int) -> None:
            self.x = x

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        obj = OldClass(7)

    assert obj.x == 7
    assert len(w) == 1
    assert issubclass(w[0].category, DeprecationWarning)
    assert "NewClass" in str(w[0].message)


def test_preserves_function_metadata() -> None:
    """The mark keeps the name and the docstring of a function."""

    @deprecated(since="3.10", removal="4.0")
    def some_function() -> int:
        """Docstring."""
        return 0

    assert some_function.__name__ == "some_function"
    assert some_function.__doc__ == "Docstring."


def test_no_alternative_no_mention() -> None:
    """Without an alternative the warning does not speak of one."""

    @deprecated(since="1.0", removal="2.0")
    def f() -> None:
        pass

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        f()

    assert "Use " not in str(w[0].message)


def test_top_level_import() -> None:
    """The package offers the mark at its root."""
    from sc_neurocore import deprecated as d

    assert d is deprecated


def test_marks_name_a_release_that_exists_and_a_later_major_one() -> None:
    """A mark was made for this version or an earlier one, and the name stays until a later major."""
    root = Path(__file__).resolve().parents[1]
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    current = tuple(int(part) for part in project["version"].split("."))
    released = (root / "CHANGELOG.md").read_text(encoding="utf-8")
    marks = {}
    for path in shipped_module_paths(root / "src"):
        source = path.read_text(encoding="utf-8")
        if "@deprecated(" not in source or path.name == "deprecation.py":
            continue
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Call) and ast.unparse(node.func) == "deprecated":
                values = {k.arg: ast.literal_eval(k.value) for k in node.keywords}
                marks[f"{path.name}:{node.lineno}"] = (values["since"], values["removal"])
    assert marks
    for place, (since, removal) in marks.items():
        assert since == project["version"] or f"## [{since}]" in released, place
        assert int(removal.split(".")[0]) > current[0], place
