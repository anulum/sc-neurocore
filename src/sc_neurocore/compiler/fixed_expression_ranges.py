# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Conservative argument ranges in fixed-point expression arithmetic
"""Bound function operands after the datapath's encoding, rounding and wrapping.

These intervals describe possible signed codes, including holes and combinations
which a model may never reach. State and input reads start at the complete word
range, independently of the initial state. The analysis does not prove trajectory
invariants or operand independence. A wrap across the signed discontinuity, an
opaque expression, or a possibly zero divisor widens the result conservatively.
Bounds on a division apply to defined evaluations only; they do not certify that
the model avoids a zero divisor.
"""

from __future__ import annotations

import ast
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction

from . import expr_lut_tables, function_units
from .lut_accuracy import GEOMETRY, lut_read_int
from .narrow_exponential_ranges import narrow_exponential_bounds, q88_exponential_bounds
from .power_units import power_code
from .signed_literals import literal_reciprocal, signed_numeric_literal
from .verilog_compiler_config import Q88
from .wide_exponential_ranges import wide_exponential_bounds

Bounds = tuple[int, int]


@dataclass(frozen=True, slots=True)
class CodeRange:
    """Inclusive signed-code bounds and reasons for conservative widening.

    Attributes
    ----------
    minimum : int
        Smallest possible code, including any unproved interior.
    maximum : int
        Largest possible code, including any unproved interior.
    notes : tuple[str, ...], default=()
        Opaque expressions or potentially undefined arithmetic encountered.
    """

    minimum: int
    maximum: int
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Refuse noninteger or reversed code intervals."""
        if (
            type(self.minimum) is not int
            or type(self.maximum) is not int
            or self.minimum > self.maximum
        ):
            raise ValueError("code ranges need ordered integer endpoints")

    def to_public_dict(self, fraction: int) -> dict[str, object]:
        """Return inclusive code and real bounds at the supplied binary fraction."""
        scale = 1 << fraction
        return {
            "codes": [self.minimum, self.maximum],
            "values": [self.minimum / scale, self.maximum / scale],
            "notes": list(self.notes),
        }


def expression_code_range(
    expression: str,
    data_width: int,
    fraction: int,
    *,
    values: Mapping[str, float] | None = None,
    variables: Iterable[str] = (),
    rounding: str = "truncate",
    function_lowering: str = "v2",
) -> CodeRange:
    """Infer a function operand's conservative range after signed word narrowing.

    Parameters
    ----------
    expression : str
        Equation expression, evaluated with the fixed C/Rust/Verilog rules.
    data_width : int
        Signed word width.
    fraction : int
        Number of binary fraction bits.
    values : Mapping[str, float] | None, default=None
        Fixed parameters and constants, encoded before expression arithmetic.
    variables : Iterable[str], default=()
        State names. They take precedence over fixed values and named constants.
        Other unknown names are also unconstrained signed-word inputs.
    rounding : str, default='truncate'
        Product policy: ``truncate``, ``nearest`` or ``bankers``.
    function_lowering : str, default='v2'
        ``v2`` or ``lut-v1``; constant function calls follow the selected units.

    Returns
    -------
    CodeRange
        Inclusive interval containing every defined signed-word result.

    Raises
    ------
    ValueError
        For an invalid format, policy, or literal division/modulo operand.

    Notes
    -----
    The expression parser raises SyntaxError for malformed source.
    """
    if not 2 <= data_width <= 64 or not 0 <= fraction < data_width:
        raise ValueError("argument ranges need 2 <= data_width <= 64 and 0 <= fraction < width")
    if rounding not in {"truncate", "nearest", "bankers"}:
        raise ValueError(f"unknown product rounding {rounding!r}")
    if function_lowering not in {"lut-v1", "v2"}:
        raise ValueError(f"unknown function lowering {function_lowering!r}")
    if function_lowering == "v2" and data_width <= function_units.MAX_WIDTH:
        function_units.check_format(data_width, fraction)
    analysis = _Ranges(
        data_width, fraction, values or {}, frozenset(variables), rounding, function_lowering
    )
    bounds = analysis.infer(ast.parse(expression, mode="eval").body)
    result = analysis.word if bounds is None else _wrap(bounds, data_width)
    return CodeRange(*result, tuple(sorted(analysis.notes)))


def native_denominator_range(
    node: ast.AST,
    q: Q88,
    values: Mapping[str, float],
    variables: frozenset[str],
    *,
    variable_ranges: Mapping[str, Bounds] | None = None,
) -> Bounds | None:
    """Bound a native quotient operand at its full signed intermediate width.

    Parameters
    ----------
    node : ast.AST
        Authored denominator. The proof admits numeric leaves, unary signs,
        addition, subtraction, multiplication, division, small integer powers,
        and exp and exprel calls.
    q : Q88
        Numeric configuration of the native graph.
    values : Mapping[str, float]
        Fixed parameters and constants before Q encoding.
    variables : frozenset[str]
        Live bindings, each initially bounded by the full signed word.
    variable_ranges : Mapping[str, Bounds] | None, default=None
        Inclusive signed-code bounds established by the selected source branch
        for live bindings.

    Returns
    -------
    Bounds | None
        Inclusive wide bounds, or None when the supported arithmetic cannot
        bound the expression. Nested quotients must have a defined denominator.
    """
    if not q.signed or q.rounding not in {"truncate", "nearest", "bankers"}:
        return None
    analysis = _Ranges(
        q.data_width,
        q.fraction,
        values,
        variables,
        q.rounding,
        q.function_lowering,
        variable_ranges,
    )
    try:
        if not _proof_arithmetic(node):
            return None
        bounds = analysis.infer(node)
    except (ValueError, OverflowError):
        return None
    return None if bounds is None else _wrap(bounds, 2 * q.data_width)


def _proof_arithmetic(node: ast.AST) -> bool:
    """Recognise the native arithmetic whose enclosing widths are mirrored here."""
    if isinstance(node, ast.Name):
        return True
    if isinstance(node, ast.Constant):
        return type(node.value) in {int, float}
    if isinstance(node, ast.UnaryOp):
        return isinstance(node.op, (ast.UAdd, ast.USub)) and _proof_arithmetic(node.operand)
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.Pow):
            exponent = node.right
            return (
                isinstance(exponent, ast.Constant)
                and type(exponent.value) in {int, float}
                and expr_lut_tables.classify_power(exponent, "v2")[0] == "multiply"
                and _proof_arithmetic(node.left)
            )
        return (
            isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div))
            and _proof_arithmetic(node.left)
            and _proof_arithmetic(node.right)
        )
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in {"exp", "exprel"}
        and len(node.args) == 1
        and not node.keywords
        and _proof_arithmetic(node.args[0])
    )


def _wrap(bounds: Bounds, width: int) -> Bounds:
    """Keep the exact shifted interval unless it crosses a signed discontinuity."""
    low, high = bounds
    half, period = 1 << (width - 1), 1 << width
    first, last = (low + half) // period, (high + half) // period
    return (low - first * period, high - first * period) if first == last else (-half, half - 1)


def _product_steps(
    products: Bounds, width: int, fraction: int, rounding: str
) -> tuple[Bounds, Bounds]:
    """Return the biased wide codes and the shifted codes before either narrowing."""
    low, high = _wrap(products, width)
    if not fraction or rounding == "truncate":
        return (low, high), (low >> fraction, high >> fraction)
    half = 1 << (fraction - 1)
    if rounding == "nearest":
        biased = (low + half - int(low < 0), high + half - int(high < 0))
    else:
        biased = (low + half, high + half)
    low, high = _wrap(biased, width)

    def shift(value: int) -> int:
        """Clear the low bit at a half tie for nearest-even rounding."""
        code = value >> fraction
        if rounding == "bankers" and value % (1 << fraction) == 0:
            return code & ~1
        return code

    return biased, (shift(low), shift(high))


def _quotient_bounds(shifted: Bounds, right: Bounds) -> Bounds:
    """Bound signed integer division towards zero on a nonzero divisor interval."""
    quotients = [
        (-1 if (a < 0) != (b < 0) else 1) * (abs(a) // abs(b)) for a in shifted for b in right
    ]
    return (min(quotients), max(quotients))


class _Ranges:
    """Carry wide sums until a real datapath narrowing point."""

    def __init__(
        self,
        width: int,
        fraction: int,
        values: Mapping[str, float],
        variables: frozenset[str],
        rounding: str,
        lowering: str,
        variable_ranges: Mapping[str, Bounds] | None = None,
    ) -> None:
        self.width, self.fraction = width, fraction
        self.scale = 1 << fraction
        self.word = (-(1 << (width - 1)), (1 << (width - 1)) - 1)
        self.values, self.variables = values, variables
        self.variable_ranges = {} if variable_ranges is None else variable_ranges
        self.rounding, self.lowering = rounding, lowering
        self.notes: set[str] = set()

    def encode(self, value: int | float) -> Bounds:
        code = round(Fraction(value) * self.scale)
        return _wrap((code, code), self.width)

    def multiply(self, left: Bounds, right: Bounds) -> Bounds:
        products = [a * b for a in left for b in right]
        _, shifted = _product_steps(
            (min(products), max(products)), self.width * 2, self.fraction, self.rounding
        )
        return _wrap(shifted, self.width)

    def infer(self, node: ast.AST) -> Bounds | None:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return self.encode(float(node.value))
        if isinstance(node, ast.Name):
            if node.id in self.variables:
                return self.variable_ranges.get(node.id, self.word)
            if node.id in self.values:
                return self.encode(self.values[node.id])
            if node.id in expr_lut_tables.NAMED_CONSTANTS:
                return self.encode(expr_lut_tables.NAMED_CONSTANTS[node.id])
            return self.word
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            literal = signed_numeric_literal(node)
            if literal is not None:
                return self.encode(float(literal))
            value = self.infer(node.operand)
            return (
                None
                if value is None
                else (-value[1], -value[0])
                if isinstance(node.op, ast.USub)
                else value
            )
        if isinstance(node, (ast.Compare, ast.BoolOp)):
            return (0, self.scale)
        if isinstance(node, ast.IfExp):
            left, right = self.infer(node.body), self.infer(node.orelse)
            return (
                None
                if left is None or right is None
                else (min(left[0], right[0]), max(left[1], right[1]))
            )
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            return self.call(node)
        if isinstance(node, ast.BinOp):
            return self.binary(node)
        self.notes.add(f"opaque {type(node).__name__}; no narrower bound")
        return None

    def binary(self, node: ast.BinOp) -> Bounds | None:
        left = self.infer(node.left)
        if left is None:
            return None
        if isinstance(node.op, ast.Pow):
            kind, exponent = expr_lut_tables.classify_power(
                node.right, self.lowering, set(self.values) | self.variables
            )
            if kind == "multiply":
                assert exponent is not None
                result = left
                for _ in range(int(exponent) - 1):
                    result = self.multiply(result, left)
                return result
            if kind in {"sqrt", "cbrt"}:
                return self.unit(kind, [left])
            base = _wrap(left, self.width)
            dynamic = self.infer(node.right) if exponent is None else None
            if base[0] == base[1] and (
                exponent is not None or dynamic is not None and dynamic[0] == dynamic[1]
            ):
                code = power_code(
                    base[0],
                    self.width,
                    self.fraction,
                    exponent=exponent,
                    exponent_code=None if dynamic is None else _wrap(dynamic, self.width)[0],
                )
                return (code, code)
            return self.word
        if (
            isinstance(node.op, ast.Div)
            and isinstance(node.right, ast.Constant)
            and isinstance(node.right.value, (int, float))
        ):
            return self.multiply(left, self.encode(literal_reciprocal(node.right.value)))
        if isinstance(node.op, (ast.Mod, ast.FloorDiv)):
            return self.period(node, left)
        right = self.infer(node.right)
        if right is None:
            return None
        if isinstance(node.op, ast.Add):
            return (left[0] + right[0], left[1] + right[1])
        if isinstance(node.op, ast.Sub):
            return (left[0] - right[1], left[1] - right[0])
        if isinstance(node.op, ast.Mult):
            return self.multiply(left, right)
        if isinstance(node.op, ast.Div):
            right = _wrap(right, 2 * self.width)
            if right[0] <= 0 <= right[1]:
                self.notes.add("divisor may be zero; bound applies only to defined evaluations")
                return None
            shifted = _wrap((left[0] * self.scale, left[1] * self.scale), 2 * self.width)
            return _wrap(_quotient_bounds(shifted, right), self.width)
        self.notes.add(f"opaque {type(node.op).__name__}; no narrower bound")
        return None

    def period(self, node: ast.BinOp, left: Bounds) -> Bounds:
        if (
            not isinstance(node.right, ast.Constant)
            or not isinstance(node.right.value, (int, float))
            or isinstance(node.right.value, bool)
            or node.right.value <= 0
        ):
            raise ValueError("modulo and floor division need an admitted positive literal")
        value = node.right.value
        if value > self.word[1] / self.scale:
            raise ValueError("period exceeds the signed fixed-point maximum")
        low, high = _wrap(left, self.width)
        if isinstance(node.op, ast.FloorDiv):
            if type(value) is not int or value & (value - 1):
                raise ValueError("floor divisor must be an integer power of two")
            return _wrap(
                (
                    (low // (value * self.scale)) * self.scale,
                    (high // (value * self.scale)) * self.scale,
                ),
                self.width,
            )
        code = round(value * self.scale)
        if code <= 0:
            raise ValueError("modulo period underflows to zero")
        return (low % code, high % code) if low // code == high // code else (0, code - 1)

    def call(self, node: ast.Call) -> Bounds | None:
        assert isinstance(node.func, ast.Name)
        name = node.func.id
        arguments = [self.infer(arg) for arg in node.args]
        if not arguments or any(arg is None for arg in arguments):
            self.notes.add(f"opaque {name} result; no narrower bound")
            return None
        args = [arg for arg in arguments if arg is not None]
        return self.call_bounds(name, args)

    def call_bounds(self, name: str, args: list[Bounds]) -> Bounds | None:
        """Apply the same inline selection or function unit to evaluated arguments."""
        if name == "abs":
            low, high = args[0]
            return (0 if low <= 0 <= high else min(abs(low), abs(high)), max(abs(low), abs(high)))
        if name in {"min", "max"}:
            operation = min if name == "min" else max
            return (operation(arg[0] for arg in args), operation(arg[1] for arg in args))
        if name == "clip" and len(args) == 3:
            value, lower, upper = args
            return (min(max(value[0], lower[0]), upper[0]), min(max(value[1], lower[1]), upper[1]))
        unit = expr_lut_tables.V2_UNIT_FOR.get(name)
        if unit is not None:
            return self.unit(unit, args)
        self.notes.add(f"opaque {name} result; no narrower bound")
        return None

    def unit(self, name: str, args: list[Bounds]) -> Bounds:
        words = [_wrap(arg, self.width) for arg in args]
        if name in {"exp", "exprel"}:
            if self.lowering == "lut-v1":
                # Read the same cells as the graph, including the two clamped tails.
                # A table change must invalidate a proof even after a cached lookup.
                generate = (
                    expr_lut_tables.exp_lut_entries
                    if name == "exp"
                    else expr_lut_tables.exprel_lut_entries
                )
                entries = generate(self.width, self.fraction)

                def index(code: int) -> int:
                    """Map a signed code to the symmetric grid starting at -16 in eighths."""
                    return max(0, min(len(entries) - 1, 128 + (code * 8 // self.scale)))

                low, high = words[0]
                cells = entries[index(low) : index(high) + 1]
                return min(cells), max(cells)
            if (self.width, self.fraction) == (16, 8):
                return q88_exponential_bounds(name, words[0])
        if all(low == high for low, high in words):
            if self.lowering == "v2" or name in expr_lut_tables.EXACT_FUNCTIONS:
                result = function_units.evaluate(
                    name,
                    words[0][0],
                    self.width,
                    self.fraction,
                    additional_inputs=tuple(arg[0] for arg in words[1:]),
                )
                return (result, result)
            if name in GEOMETRY:
                result = lut_read_int(name, words[0][0], self.width, self.fraction)
                return (result, result)
            self.notes.add(f"{name} has no legacy table; no narrower bound")
        if name in {"exp", "exprel"}:
            if self.width > function_units.MAX_WIDTH:
                return wide_exponential_bounds(name, words[0], self.width, self.fraction)
            if (self.width, self.fraction) == (32, 16):
                return narrow_exponential_bounds(name, words[0])
        if name == "exp":
            # The table and structured programs saturate to a nonnegative code.
            return (0, self.word[1])
        return self.word
