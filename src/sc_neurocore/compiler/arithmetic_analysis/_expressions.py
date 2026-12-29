# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Width-aware arithmetic inside a fixed-point expression

"""Evaluate selected expression paths at the widths assigned by equation lowering."""

from __future__ import annotations

import ast
from dataclasses import dataclass

from .. import expr_lut_tables as tables
from ..fixed_expression_ranges import Bounds, _Ranges
from ..function_unit_programs import program
from ..lut_accuracy import lut_read_int
from ..power_units import power_code
from ..signed_literals import literal_reciprocal, scalar_literal, signed_numeric_literal
from ._predicates import Environment, partition
from ._words import Site, Trace, add, hull


@dataclass(frozen=True, slots=True)
class Expressions:
    """Track one field at one stage, retaining the source of each conversion."""

    trace: Trace
    location: str
    stage: str

    def site(self, node: ast.expr) -> Site:
        """Attach a boundary to a subtree of this field."""
        return Site(self.trace, self.location, self.stage, node)

    def wide(self, node: ast.expr, env: Environment) -> Bounds:
        """Evaluate a comparator operand or a full-width arithmetic input."""
        return self.value(node, env, 2 * self.trace.q.data_width)

    def value(self, node: ast.expr, env: Environment, width: int) -> Bounds:
        """Evaluate one subtree in its consumer's signed context."""
        literal = signed_numeric_literal(node)
        if literal is not None:
            return self.trace.constant(float(literal))
        if isinstance(node, ast.Constant):
            value = scalar_literal(node)
            self.trace.q.require_in_range(value, "scalar literal")
            return self.trace.constant(value)
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            if node.id in tables.NAMED_CONSTANTS:
                return self.trace.constant(tables.NAMED_CONSTANTS[node.id])
            raise ValueError(f"unbound equation name {node.id!r}")
        if isinstance(node, ast.BinOp):
            return self._binary(node, env, width)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            low, high = self.value(node.operand, env, width)
            if isinstance(node.op, ast.USub):
                return self.site(node).narrow((-high, -low), width, "negation")
            return low, high
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            return self._call(node.func.id, node, env, width)
        return self._selection(node, env, width)

    def _selection(self, node: ast.expr, env: Environment, width: int) -> Bounds:
        """Evaluate only feasible branches and scale numeric comparisons to one."""
        if isinstance(node, (ast.Compare, ast.BoolOp)):
            yes, no = partition(node, env, self.wide, self.trace)
            self.trace.q.require_in_range(1, "numeric comparison")
            one = 1 << self.trace.q.fraction
            return (one if no is None else 0, 0 if yes is None else one)
        if not isinstance(node, ast.IfExp):
            raise ValueError(f"unsupported arithmetic expression {ast.unparse(node)!r}")
        yes, no = partition(node.test, env, self.wide, self.trace)
        if yes is None:
            assert no is not None
            return self.value(node.orelse, no, width)
        left = self.value(node.body, yes, width)
        return left if no is None else hull(left, self.value(node.orelse, no, width))

    def _binary(self, node: ast.BinOp, env: Environment, width: int) -> Bounds:
        """Carry sums through the enclosing context and narrow products separately."""
        site = self.site(node)
        if isinstance(node.op, (ast.Add, ast.Sub)):
            a = self.value(node.left, env, width)
            b = self.value(node.right, env, width)
            if isinstance(node.op, ast.Add):
                return site.narrow(add(a, b), width, "addition")
            diff = (0, 0) if self.trace.same(node.left, node.right) else add(a, (-b[1], -b[0]))
            return site.narrow(diff, width, "subtraction")
        q = self.trace.q
        if isinstance(node.op, (ast.Mod, ast.FloorDiv)):
            return self._ranges().period(node, self.value(node.left, env, q.data_width))
        if isinstance(node.op, ast.Pow):
            return self._power(node, env)
        left = self.wide(node.left, env)
        if isinstance(node.op, ast.Mult):
            same = self.trace.same(node.left, node.right)
            return site.multiply(left, self.wide(node.right, env), square=same)
        if not isinstance(node.op, ast.Div):
            raise ValueError(f"unsupported arithmetic operation {ast.unparse(node)!r}")
        if isinstance(node.right, ast.Constant):
            return site.multiply(
                left, self.trace.constant(literal_reciprocal(scalar_literal(node.right)))
            )
        return site.divide(left, self.wide(node.right, env))

    def _power(self, node: ast.BinOp, env: Environment) -> Bounds:
        """Mirror each narrowed multiply or the selected root or power unit."""
        q, site = self.trace.q, self.site(node)
        kind, exponent = tables.classify_power(node.right, q.function_lowering, env)
        if kind == "multiply":
            assert exponent is not None
            left = self.wide(node.left, env)
            result = site.multiply(left, left, square=True)
            for _ in range(2, int(exponent)):
                result = site.multiply(result, left)
            return result
        base = self.value(node.left, env, q.data_width)
        if kind in {"sqrt", "cbrt"}:
            return self.unit(kind, [base])
        right = self.value(node.right, env, q.data_width) if exponent is None else None
        if base[0] != base[1] or (right is not None and right[0] != right[1]):
            return self.trace.word
        code = power_code(
            base[0],
            q.data_width,
            q.fraction,
            exponent=exponent,
            exponent_code=None if right is None else right[0],
        )
        return code, code

    def _ranges(self) -> _Ranges:
        """Share the existing function and period bounds with denominator analysis."""
        q = self.trace.q
        return _Ranges(q.data_width, q.fraction, {}, frozenset(), q.rounding, q.function_lowering)

    def unit(self, name: str, args: list[Bounds]) -> Bounds:
        """Evaluate one fixed-word function and retain any unresolved bounds."""
        q = self.trace.q
        if (
            q.function_lowering == "lut-v1"
            and name in {"exp", "exprel"}
            and args[0][0] == args[0][1]
        ):
            code = lut_read_int(name, args[0][0], q.data_width, q.fraction)
            return code, code
        if q.function_lowering == "v2" and all(lo == hi for lo, hi in args):
            # A single transition needs one execution of the selected program.
            # Leave domain scans to the interval proof, including Q8.8 exp/exprel.
            code = program(name, q.data_width, q.fraction).evaluate(
                args[0][0], additional_inputs=tuple(low for low, _ in args[1:])
            )
            return code, code
        ranges = self._ranges()
        bounds = ranges.unit(name, args)
        self.trace.unknown.update(ranges.notes)
        return bounds

    def _call(self, name: str, node: ast.Call, env: Environment, width: int) -> Bounds:
        """Compare before a clip and narrow only the result selected for the caller."""
        if name in tables.RANDOM_FUNCTIONS or name not in tables.SUPPORTED_FUNCTIONS:
            self.trace.unknown.add(f"{self.location} uses {name} without a deterministic bound")
            return self.trace.word
        tables.check_call_arguments(name, node)
        q = self.trace.q
        if name in tables.V2_ONLY_FUNCTIONS and q.function_lowering != "v2":
            raise ValueError(f"{name} requires function_lowering='v2'")
        if name in tables.V2_UNIT_FOR:
            args = [self.value(arg, env, q.data_width) for arg in node.args]
            return self.unit(tables.V2_UNIT_FOR[name], args)
        result = self._ranges().call_bounds(name, [self.wide(arg, env) for arg in node.args])
        assert result is not None
        return self.site(node).narrow(result, width, name)
