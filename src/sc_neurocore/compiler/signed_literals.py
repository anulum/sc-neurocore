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
import math

from ..refusals import AuthoredRefusal
from .verilog_compiler_config import Q88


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


def literal_reciprocal(value: float) -> float:
    """Compute a finite multiplier before fixed-point encoding.

    Parameters
    ----------
    value : float
        Literal denominator in a division expression.

    Returns
    -------
    float
        Reciprocal before the target applies its rounding policy.

    Raises
    ------
    AuthoredRefusal
        If the literal is zero or its reciprocal overflows.
    """
    if value == 0:
        raise AuthoredRefusal("an expression divides by the literal 0")
    reciprocal = 1.0 / value
    if not math.isfinite(reciprocal):
        raise AuthoredRefusal("Division by this literal produces a non-finite reciprocal")
    return reciprocal


def floor_divisor(node: ast.expr, q: Q88) -> int:
    """Validate the shift divisor shared by fixed-point source emitters.

    Parameters
    ----------
    node : ast.expr
        Right operand of floor division.
    q : Q88
        Target fixed-point format.

    Returns
    -------
    int
        Positive power of two in unscaled units.

    Raises
    ------
    AuthoredRefusal
        If the divisor cannot be represented by the shift implementation.
    """
    if not isinstance(node, ast.Constant) or type(node.value) is not int:
        raise AuthoredRefusal("Floor divisor must be a positive integer power-of-two literal")
    divisor = node.value
    if divisor <= 0 or divisor & (divisor - 1):
        raise AuthoredRefusal("Floor divisor must be a positive integer power-of-two literal")
    if divisor > q.max_value:
        raise AuthoredRefusal(f"Floor divisor {divisor} exceeds fixed-point maximum {q.max_value}")
    return divisor


def modulo_period(node: ast.expr, q: Q88) -> int:
    """Encode a positive period for the signed remainder correction.

    Parameters
    ----------
    node : ast.expr
        Right operand of modulo.
    q : Q88
        Target fixed-point format.

    Returns
    -------
    int
        Period in fixed-point units.

    Raises
    ------
    AuthoredRefusal
        If the operand is not a positive literal that fits the target.
    """
    if (
        not isinstance(node, ast.Constant)
        or isinstance(node.value, bool)
        or not isinstance(node.value, (int, float))
    ):
        raise AuthoredRefusal("Modulo divisor must be a positive numeric literal")
    period = float(node.value)
    if not math.isfinite(period) or period <= 0.0:
        raise AuthoredRefusal("Modulo divisor must be a finite positive numeric literal")
    if period > q.max_value:
        raise AuthoredRefusal(f"Modulo divisor {period} exceeds fixed-point maximum {q.max_value}")
    code = round(period * (1 << q.fraction))
    if code <= 0:
        raise AuthoredRefusal(f"Modulo divisor {period} underflows at fraction={q.fraction}")
    return code


def scalar_literal(node: ast.Constant) -> float:
    """Read a scalar literal without replacing an unsupported value with zero.

    Parameters
    ----------
    node : ast.Constant
        Literal used as a value or comparison operand.

    Returns
    -------
    float
        Numeric value before target encoding, with booleans mapped to zero or one.

    Raises
    ------
    AuthoredRefusal
        If the supplied literal has no real scalar representation.
    """
    if not isinstance(node.value, (int, float)):
        raise AuthoredRefusal("Compiled equations require real numeric literals")
    return float(node.value)
