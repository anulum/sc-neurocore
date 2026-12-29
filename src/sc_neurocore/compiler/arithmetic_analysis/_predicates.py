# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Feasible branches of fixed-point comparisons

"""Restrict live signed codes before evaluating selected expressions."""

from __future__ import annotations

import ast
from collections.abc import Callable
from typing import TypeAlias

from ..fixed_expression_ranges import Bounds
from ._words import Trace, hull

Environment: TypeAlias = dict[str, Bounds]
Wide: TypeAlias = Callable[[ast.expr, Environment], Bounds]
Branches: TypeAlias = tuple[Environment | None, Environment | None]


def join(left: Environment | None, right: Environment | None) -> Environment | None:
    """Take the interval hull where two feasible paths meet."""
    if left is None or right is None:
        return right if left is None else left
    return {name: hull(value, right[name]) for name, value in left.items()}


def _ordered(
    env: Environment,
    left: ast.expr,
    right: ast.expr,
    a: Bounds,
    b: Bounds,
    gap: int,
) -> Environment | None:
    """Restrict a pair to left + gap <= right in signed integer codes."""
    if a[0] + gap > b[1]:
        return None
    result = env.copy()
    if isinstance(left, ast.Name) and left.id in env:
        result[left.id] = (a[0], min(a[1], b[1] - gap))
    if isinstance(right, ast.Name) and right.id in env:
        result[right.id] = (max(b[0], a[0] + gap), b[1])
    return result


def _compare(
    left: ast.expr, op: ast.cmpop, right: ast.expr, env: Environment, wide: Wide, trace: Trace
) -> Branches:
    """Split the domain for a pair of ordered operands at the width of the comparator."""
    if not isinstance(op, (ast.Lt, ast.Gt, ast.LtE, ast.GtE)):
        raise ValueError("fixed-point comparisons require <, <=, > or >=")
    if isinstance(op, (ast.Gt, ast.GtE)):
        left, right = right, left
    gap = int(isinstance(op, (ast.Lt, ast.Gt)))
    a, b = wide(left, env), wide(right, env)
    if trace.same(left, right):
        return (None, env) if gap else (env, None)
    return (
        _ordered(env, left, right, a, b, gap),
        _ordered(env, right, left, b, a, 1 - gap),
    )


def partition(node: ast.expr, env: Environment, wide: Wide, trace: Trace) -> Branches:
    """Return true and false environments, with an absent side for an infeasible branch."""
    if isinstance(node, ast.Compare):
        true: Environment | None = env
        false = None
        left = node.left
        for op, right in zip(node.ops, node.comparators, strict=True):
            if true is None:
                break
            true, failed = _compare(left, op, right, true, wide, trace)
            false = join(false, failed)
            left = right
        return true, false
    if isinstance(node, ast.BoolOp):
        return _boolean(node, env, wide, trace)
    if isinstance(node, ast.IfExp):
        yes, no = partition(node.test, env, wide, trace)
        a, b = partition(node.body, yes, wide, trace) if yes is not None else (None, None)
        c, d = partition(node.orelse, no, wide, trace) if no is not None else (None, None)
        return join(a, c), join(b, d)
    low, high = wide(node, env)
    return (None if low == high == 0 else env, env if low <= 0 <= high else None)


def _boolean(node: ast.BoolOp, env: Environment, wide: Wide, trace: Trace) -> Branches:
    """Retain the domain under which each successive boolean operand is evaluated."""
    conjunction = isinstance(node.op, ast.And)
    remaining: Environment | None = env
    finished = None
    for child in node.values:
        if remaining is None:
            break
        yes, no = partition(child, remaining, wide, trace)
        remaining, done = (yes, no) if conjunction else (no, yes)
        finished = join(finished, done)
    return (remaining, finished) if conjunction else (finished, remaining)
