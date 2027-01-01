# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — A repository tool that goes on after its committed end

"""Lay out a copy of a repository tool whose tables or limits are others, and load it from there.

A tool keeps its decisions in tables of its own file. A test that asks what the tool does with
another decision writes that decision into a copy, as a person would into the file, and leaves the
committed tool and everybody who imported it alone.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

REPOSITORY = Path(__file__).resolve().parents[1]


def changed_tool_file(root: Path, tool: str, addition: str) -> Path:
    """Write ``root/tools/<tool>.py``: the committed source followed by ``addition``.

    Parameters
    ----------
    root : Path
        A directory owned by the test.
    tool : str
        The name of a module directly below ``tools``.
    addition : str
        Python source. A later definition of a name replaces the committed one.

    Returns
    -------
    Path
        The copy. The program finds the root of its checkout by this place.
    """
    copy = root / "tools" / f"{tool}.py"
    copy.parent.mkdir(exist_ok=True)
    committed = (REPOSITORY / "tools" / f"{tool}.py").read_text(encoding="utf-8")
    start = '\nif __name__ == "__main__":\n'
    body, found, program = committed.partition(start)
    copy.write_text(f"{body}\n\n{addition}\n{found}{program}", encoding="utf-8")
    return copy


def changed_tool(root: Path, tool: str, addition: str) -> ModuleType:
    """Load the copy that :func:`changed_tool_file` writes, under a name nobody else imports.

    Parameters
    ----------
    root, tool, addition
        As for :func:`changed_tool_file`.

    Returns
    -------
    ModuleType
        The module of the copy.
    """
    copy = changed_tool_file(root, tool, addition)
    spec = importlib.util.spec_from_file_location(f"changed_{tool}", copy)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # A dataclass looks its module up by name while it is made.
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        del sys.modules[spec.name]
    return module


__all__ = ["changed_tool", "changed_tool_file"]
