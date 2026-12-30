# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Public Python declarations covered by the documentation policy

"""Find missing or short documentation without importing the candidate module."""

from __future__ import annotations

import ast
from collections.abc import Iterator
from typing import TypeGuard

from tools.docstring_policy_scope import FilePolicy

_DocumentedNode = ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef


def _public_function(node: ast.stmt) -> TypeGuard[ast.FunctionDef | ast.AsyncFunctionDef]:
    """Exclude private methods and overload signatures documented by their implementation."""
    return (
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and not node.name.startswith("_")
        and not any(
            (isinstance(d, ast.Name) and d.id == "overload")
            or (isinstance(d, ast.Attribute) and d.attr == "overload")
            for d in node.decorator_list
        )
    )


def public_definitions(tree: ast.Module) -> Iterator[tuple[str, _DocumentedNode]]:
    """Yield public classes, their direct methods and module-level functions.

    Parameters
    ----------
    tree : ast.Module
        Parsed Python source for one file in the documentation policy.

    Yields
    ------
    tuple[str, _DocumentedNode]
        Policy name and declaration in source order. A method name includes its class.
    """
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
            yield node.name, node
            for item in node.body:
                if _public_function(item):
                    yield f"{node.name}.{item.name}", item
        elif _public_function(node):
            yield node.name, node


def missing_docstrings(tree: ast.Module, rule: FilePolicy, minimum_chars: int) -> list[str]:
    """List required docstrings that fall below the policy's length after trimming.

    Parameters
    ----------
    tree : ast.Module
        Parsed Python source to check.
    rule : FilePolicy
        Module requirement and permitted omissions for this file.
    minimum_chars : int
        Least number of characters required after stripping whitespace.

    Returns
    -------
    list[str]
        Module diagnostic followed by any undocumented public names in source order.
    """
    missing: list[str] = []
    if rule.require_module and len((ast.get_docstring(tree) or "").strip()) < minimum_chars:
        missing.append("module docstring")
    for name, node in public_definitions(tree):
        if (
            name not in rule.allow_missing
            and len((ast.get_docstring(node) or "").strip()) < minimum_chars
        ):
            missing.append(name)
    return missing
