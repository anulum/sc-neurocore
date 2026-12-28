# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Authored equation division admission

"""Keep user divisions distinct from totalized structured function-program divisions."""

from __future__ import annotations

import ast
import math
from dataclasses import dataclass, field

from ...neurons.equation_builder import EquationNeuron
from ...refusals import AuthoredRefusal
from ..equation_lowering import equation_expressions
from ..fixed_expression_ranges import Bounds, native_denominator_range
from ..narrow_exponential_ranges import (
    finite_offset_exp_fourths,
    q1616_offset_exp_fourth_power_excludes_zero,
)
from ..signed_literals import signed_numeric_literal
from ..verilog_compiler_config import Q88
from ..wide_exponential_ranges import q3232_offset_exp_fourth_power_excludes_zero


class DivisorProofError(AuthoredRefusal):
    """The native graph cannot exclude a zero word on a reachable division path."""


@dataclass(frozen=True, slots=True)
class _BranchFacts:
    """Signed-code interval and separate zero exclusion at a source branch."""

    ranges: dict[str, Bounds] = field(default_factory=dict)
    nonzero: frozenset[str] = frozenset()


def _combine(facts: list[_BranchFacts], *, all_hold: bool) -> _BranchFacts:
    """Intersect facts on conjunction and take an interval hull on disjunction."""
    if all_hold:
        names = set().union(*(item.ranges for item in facts))
        nonzero = frozenset().union(*(item.nonzero for item in facts))
        lower, upper = max, min
    else:
        names = set(facts[0].ranges).intersection(*(item.ranges for item in facts[1:]))
        nonzero = facts[0].nonzero.intersection(*(item.nonzero for item in facts[1:]))
        lower, upper = min, max
    ranges = {}
    for name in names:
        bounds = [item.ranges[name] for item in facts if name in item.ranges]
        lo, hi = lower(bound[0] for bound in bounds), upper(bound[1] for bound in bounds)
        # A contradictory guard need not make an otherwise unsupported node admissible.
        if lo <= hi:
            ranges[name] = (lo, hi)
    return _BranchFacts(ranges, nonzero)


def _clipped_map_ranges(
    neuron: EquationNeuron, q: Q88, fixed: dict[str, float], changing: frozenset[str]
) -> dict[str, tuple[Bounds, ...]]:
    """Bound register reads by the initial word and every possible map write.

    An outer clip compares wide values before the map commits the new word.
    Its limits must each resolve to a single code and fit without narrowing.
    A reset can bypass that clip, and a clipped derivative cannot bound a sum.
    """
    if neuron.method != "map":
        return {}
    rail = 1 << (q.data_width - 1)
    ranges: dict[str, tuple[Bounds, ...]] = {}
    for name, expression in neuron.equations.items():
        node = ast.parse(expression, mode="eval").body
        if not (
            name not in neuron.reset_rules
            and isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "clip"
            and len(node.args) == 3
            and not node.keywords
        ):
            continue
        lower = native_denominator_range(node.args[1], q, fixed, changing)
        upper = native_denominator_range(node.args[2], q, fixed, changing)
        if (
            lower is None
            or upper is None
            or not -rail <= lower[0] == lower[1] <= upper[0] == upper[1] < rail
        ):
            continue
        initial = q.encode(neuron.initial_state[name])
        if initial >= rail:
            initial -= 2 * rail
        ranges[name] = ((lower[0], upper[0]),)
        # No register read can fall in the gap between reset and the first write.
        if not lower[0] <= initial <= upper[0]:
            ranges[name] += ((initial, initial),)
    return ranges


def validate_division(neuron: EquationNeuron, q: Q88, *, correlate_products: bool = True) -> None:
    """Require a denominator whose encoded value excludes zero.

    Parameters
    ----------
    neuron : EquationNeuron
        Original expressions before introducing totalized compiler intrinsics.
    q : Q88
        Word geometry used to encode constants and comparison boundaries.
    correlate_products : bool, optional
        Whether explicit multiplies and their neighbouring operands sample
        the same clock cycle. Registered products can contain earlier inputs.

    Raises
    ------
    ValueError
        A source divisor may encode zero. Parameter division is retained as a
        quotient; its AST is never rewritten to literal reciprocal arithmetic.
    """
    fixed = {**neuron.parameters, **neuron.constants}
    changing = frozenset({*neuron.equations, *(f"{name}_prev" for name in neuron.equations), "I"})
    clipped = _clipped_map_ranges(neuron, q, fixed, changing) if correlate_products else {}
    nonzero = frozenset(
        name for name, value in fixed.items() if name not in changing and q.encode(value) != 0
    )
    rail = 1 << (q.data_width - 1)

    def literal_code(node: ast.AST) -> int | None:
        value = signed_numeric_literal(node)
        if value is None or (isinstance(value, float) and not math.isfinite(value)):
            return None
        code = q.encode(float(value))
        if q.signed and code >= 1 << (q.data_width - 1):
            return code - (1 << q.data_width)
        return code

    def comparison(
        left: ast.expr, operation: ast.cmpop, right: ast.expr, truth: bool
    ) -> _BranchFacts:
        """Limit a live signed word using a comparison operand's encoded bounds."""
        order = type(operation)
        if not (isinstance(left, ast.Name) and left.id in changing):
            left, right = right, left
            order = {
                ast.Lt: ast.Gt,
                ast.LtE: ast.GtE,
                ast.Gt: ast.Lt,
                ast.GtE: ast.LtE,
            }.get(order, order)
        if not isinstance(left, ast.Name) or left.id not in changing:
            return _BranchFacts()
        if not truth:
            order = {
                ast.Lt: ast.GtE,
                ast.LtE: ast.Gt,
                ast.Gt: ast.LtE,
                ast.GtE: ast.Lt,
            }.get(order, order)
        if order not in (ast.Lt, ast.LtE, ast.Gt, ast.GtE):
            return _BranchFacts()
        literal = literal_code(right)
        cutoff = (
            (literal, literal)
            if literal is not None
            else native_denominator_range(right, q, fixed, changing)
        )
        if cutoff is None:
            return _BranchFacts()
        lo, hi = -rail, rail - 1
        if order in (ast.Lt, ast.LtE):
            hi = min(hi, cutoff[1] - int(order is ast.Lt))
        else:
            lo = max(lo, cutoff[0] + int(order is ast.Gt))
        proven = frozenset({left.id}) if lo > 0 or hi < 0 else frozenset()
        return _BranchFacts({left.id: (lo, hi)} if lo <= hi else {}, proven)

    def guarded(node: ast.AST, truth: bool) -> _BranchFacts:
        """Combine the necessary facts for selecting one outcome of a predicate."""
        if isinstance(node, ast.Compare):
            lefts = [node.left, *node.comparators[:-1]]
            return _combine(
                [
                    comparison(left, op, right, truth)
                    for left, op, right in zip(lefts, node.ops, node.comparators, strict=True)
                ],
                all_hold=truth,
            )
        if isinstance(node, ast.BoolOp):
            return _combine(
                [guarded(child, truth) for child in node.values],
                all_hold=isinstance(node.op, ast.And) == truth,
            )
        return _BranchFacts()

    def finite_fourth_power(denominator: ast.expr) -> bool:
        """Require the exact signed offset, power, rounding and unit of the finite proof."""
        if (
            not q.signed
            or q.data_width != 2 * q.fraction
            or (q.function_lowering != "lut-v1" and q.fraction not in {8, 16, 32})
            or q.rounding != "truncate"
            or not correlate_products
        ):
            return False
        if not (
            isinstance(denominator, ast.BinOp)
            and isinstance(denominator.op, ast.Pow)
            and isinstance(denominator.right, ast.Constant)
            and type(denominator.right.value) is int
            and denominator.right.value == 4
            and isinstance(denominator.left, ast.BinOp)
            and isinstance(denominator.left.op, ast.Add)
        ):
            return False
        left, right = denominator.left.left, denominator.left.right
        for exp, offset in ((left, right), (right, left)):
            if not (
                isinstance(exp, ast.Call)
                and isinstance(exp.func, ast.Name)
                and exp.func.id == "exp"
                and len(exp.args) == 1
                and not exp.keywords
            ):
                continue
            if literal_code(offset) == 1 << q.fraction:
                if q.function_lowering == "lut-v1" or q.data_width == 16:
                    return finite_offset_exp_fourths(q.fraction, q.function_lowering)
                if q.data_width == 64:
                    return q3232_offset_exp_fourth_power_excludes_zero()
                return q1616_offset_exp_fourth_power_excludes_zero()
        return False

    def prove_nonlinear(denominator: ast.expr, facts: _BranchFacts, where: str) -> bool:
        """Split one live code range and test interval and modular zero exclusion."""
        if not correlate_products:
            return False
        descendants = tuple(ast.walk(denominator))
        names = {part.id for part in descendants if isinstance(part, ast.Name)} & changing
        uses_exponential = any(
            isinstance(part, ast.Call)
            and isinstance(part.func, ast.Name)
            and part.func.id in {"exp", "exprel"}
            for part in descendants
        )
        if len(names) != 1:
            return False
        name = names.pop()
        writes = clipped.get(name) if where.startswith("equation ") else None
        if not uses_exponential and writes is None:
            return False
        ranges = dict(facts.ranges)
        lo, hi = ranges.get(name, (-rail, rail - 1))
        pending = [
            (max(lo, start), min(hi, end))
            for start, end in writes or ((lo, hi),)
            if lo <= end and hi >= start
        ]
        if not pending:
            return False
        scale = 1 << q.fraction

        def infer(part: ast.AST) -> Bounds | None:
            return native_denominator_range(part, q, fixed, changing, variable_ranges=ranges)

        def individual_code(part: ast.AST) -> int | None:
            bounds = infer(part)
            return bounds[0] if bounds is not None and bounds[0] == bounds[1] else None

        def excludes_zero_by_residue() -> bool:
            # A product with an exact integer factor stays a multiple of the
            # factor's power of two, even after narrowing to the signed word.
            if not isinstance(denominator, ast.BinOp) or not isinstance(
                denominator.op, (ast.Add, ast.Sub)
            ):
                return False
            left, right = denominator.left, denominator.right
            for term, product in ((left, right), (right, left)):
                if not isinstance(product, ast.BinOp) or not isinstance(product.op, ast.Mult):
                    continue
                constant = individual_code(term)
                if constant is None:
                    continue
                for operand in (product.left, product.right):
                    code = individual_code(operand)
                    if code is None or code % scale:
                        continue
                    factor = code // scale
                    modulus = min(2 * rail, factor & -factor)
                    if modulus > 1 and constant % modulus:
                        return True
            return False

        for _ in range(256):
            if not pending:
                return True
            lo, hi = pending.pop()
            ranges[name] = (lo, hi)
            interval = infer(denominator)
            if interval is not None and (interval[0] > 0 or interval[1] < 0):
                continue
            if excludes_zero_by_residue():
                continue
            if lo == hi:
                return False
            middle = (lo + hi) // 2
            pending.extend(((middle + 1, hi), (lo, middle)))
        return not pending

    def visit(node: ast.AST, facts: _BranchFacts, where: str) -> None:
        """Prove quotients in each expression, using the facts of its selected path."""
        if isinstance(node, ast.IfExp):
            visit(node.test, facts, where)
            visit(node.body, _combine([facts, guarded(node.test, True)], all_hold=True), where)
            visit(node.orelse, _combine([facts, guarded(node.test, False)], all_hold=True), where)
            return
        if isinstance(node, ast.BoolOp):
            active = facts
            truth = isinstance(node.op, ast.And)
            for child in node.values:
                visit(child, active, where)
                active = _combine([active, guarded(child, truth)], all_hold=True)
            return
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            denominator = node.right
            literal = (
                isinstance(denominator, ast.Constant)
                and isinstance(denominator.value, (int, float))
                and not isinstance(denominator.value, bool)
                and math.isfinite(denominator.value)
                and denominator.value != 0
            )
            bound = isinstance(denominator, ast.Name) and denominator.id in facts.nonzero
            unary = isinstance(denominator, ast.UnaryOp) and literal_code(denominator) not in (
                None,
                0,
            )
            # A rounded integer norm is at least one code when either encoded
            # coordinate is nonzero. A real constant rounded to zero proves nothing.
            norm = (
                isinstance(denominator, ast.Call)
                and isinstance(denominator.func, ast.Name)
                and denominator.func.id == "hypot"
                and len(denominator.args) == 2
                and not denominator.keywords
                and any(
                    literal_code(coordinate) not in (None, 0)
                    or isinstance(coordinate, ast.Name)
                    and coordinate.id in facts.nonzero
                    for coordinate in denominator.args
                )
            )
            if not literal and not bound and not unary and not norm:
                interval = native_denominator_range(
                    denominator, q, fixed, changing, variable_ranges=facts.ranges
                )
                if (interval is None or interval[0] <= 0 <= interval[1]) and not (
                    finite_fourth_power(denominator) or prove_nonlinear(denominator, facts, where)
                ):
                    raise DivisorProofError(
                        f"{where}: divisor {ast.unparse(denominator)!r} may encode zero; "
                        "provide an encoded nonzero denominator or preserve an explicit nonzero branch"
                    )
        for descendant in ast.iter_child_nodes(node):
            visit(descendant, facts, where)

    for where, expression in equation_expressions(neuron):
        visit(ast.parse(expression, mode="eval").body, _BranchFacts(nonzero=nonzero), where)
