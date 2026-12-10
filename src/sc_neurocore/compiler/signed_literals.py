# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Signed literal interpretation for fixed-point equations

"""Recognize signed numeric literals before any fixed-point arithmetic."""

from __future__ import annotations

import ast


def signed_numeric_literal(node: ast.AST) -> int | float | None:
    """Read a real numeric literal with any enclosing unary signs.

    Parameters
    ----------
    node : ast.AST
        The expression as parsed, with parentheses already removed by Python.

    Returns
    -------
    int or float or None
        The signed value if the underlying node is a real numeric literal,
        otherwise None. Names and binary arithmetic keep their own lowering.
    """
    negate = False
    while isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        if isinstance(node.op, ast.USub):
            negate = not negate
        node = node.operand
    if not isinstance(node, ast.Constant):
        return None
    value = node.value
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    return -value if negate else value
