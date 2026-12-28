# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — fixed operands shared by numeric reports and direct emission

"""Evaluate constant denominators with the arithmetic used by the generated targets."""

from __future__ import annotations

import ast
import math
from fractions import Fraction

import numpy as np

from ..neurons.equation_namespace import build_eval_namespace
from ..refusals import AuthoredRefusal
from . import expr_lut_tables, function_units
from .lut_accuracy import GEOMETRY, lut_read_int
from .power_units import power_code
from .signed_literals import signed_numeric_literal


# A unit may emit a defined sentinel even when the real function is undefined.
_Operand = tuple[int, Fraction | None]


class _FixedValue:
    """Evaluate a parameter-only expression as the RTL datapath computes it.

    Sums are exact; products and quotients are narrowed to the word as the
    bit-true kernel narrows them, under the selected rounding (truncate,
    nearest, or bankers' half-to-even exactly as the RTL's guard bit does it).
    Each known word retains its real reference when available. A hardware
    sentinel keeps its code even when the real function is undefined. An expression reading state,
    inputs or unsupported calls is not folded. In v2, parameter exponents
    use their encoded words while literal powers retain independent precision.
    """

    def __init__(
        self,
        values: dict[str, float],
        *,
        bound: frozenset[str],
        data_width: int,
        fraction: int,
        rounding: str,
        function_lowering: str = "lut-v1",
    ) -> None:
        self._values = values
        self._bound = bound
        self._dw = data_width
        self._frac = fraction
        self._rounding = rounding if fraction > 0 else "truncate"
        self._function_lowering = function_lowering

    def _wrap(self, value: int, bits: int) -> int:
        value &= (1 << bits) - 1
        return value - (1 << bits) if value >= 1 << (bits - 1) else value

    def _encode(self, value: float | Fraction) -> int:
        return self._wrap(round(Fraction(value) * (1 << self._frac)), self._dw)

    def _mul(self, left: int, right: int) -> int:
        product = self._wrap(left * right, 2 * self._dw)
        if self._frac == 0:
            return self._wrap(product, self._dw)
        half = 1 << (self._frac - 1)
        if self._rounding == "nearest":
            product = self._wrap(product + (half - 1 if product < 0 else half), 2 * self._dw)
        elif self._rounding == "bankers":
            # The RTL adds half, shifts, and clears the LSB on an exact tie.
            tie = product & ((1 << self._frac) - 1) == half
            word = self._wrap(self._wrap(product + half, 2 * self._dw) >> self._frac, self._dw)
            return word & ~1 if tie else word
        return self._wrap(product >> self._frac, self._dw)

    def evaluate(self, node: ast.AST) -> _Operand | None:
        """Return the word and optional real value, or None for an unknown word."""
        literal = signed_numeric_literal(node)
        if literal is not None:
            value_as_float = float(literal)
            return self._encode(value_as_float), Fraction(value_as_float)
        if isinstance(node, ast.Name):
            names = self._values if node.id in self._bound else expr_lut_tables.NAMED_CONSTANTS
            value = names.get(node.id)
            return None if value is None else (self._encode(float(value)), Fraction(float(value)))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            operand = self.evaluate(node.operand)
            if operand is None or isinstance(node.op, ast.UAdd):
                return operand
            return -operand[0], None if operand[1] is None else -operand[1]
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            return self._call(node.func.id, node.args)
        if isinstance(node, ast.BinOp):
            return self._binary(node)
        return None

    def _call(self, name: str, args: list[ast.expr]) -> _Operand | None:
        """Evaluate a supported unit only when every input word is known."""
        kind = expr_lut_tables.V2_UNIT_FOR.get(name)
        if kind is None or len(args) != expr_lut_tables.FUNCTION_ARITY[name][0]:
            return None
        operands = []
        for arg in args:
            operand = self.evaluate(arg)
            if operand is None:
                return None
            operands.append(operand)
        return self._unit(kind, operands)

    def _binary(self, node: ast.BinOp) -> _Operand | None:
        """Use the emitter's arithmetic, including its literal reciprocal shortcut."""
        left = self.evaluate(node.left)
        if left is None:
            return None
        if isinstance(node.op, ast.Pow):
            return self._exponentiation(left, node.right)
        right = self.evaluate(node.right)
        if right is None:
            return None
        a, b = left[1], right[1]
        if isinstance(node.op, ast.Add):
            return left[0] + right[0], None if a is None or b is None else a + b
        if isinstance(node.op, ast.Sub):
            return left[0] - right[0], None if a is None or b is None else a - b
        if isinstance(node.op, ast.Mult):
            return self._mul(left[0], right[0]), None if a is None or b is None else a * b
        if not isinstance(node.op, ast.Div):
            return None
        return self._divide(node.right, left, right)

    def _divide(self, divisor: ast.expr, left: _Operand, right: _Operand) -> _Operand | None:
        """Distinguish literal reciprocal multiplication from signed word division."""
        a, b = left[1], right[1]
        if isinstance(divisor, ast.Constant) and signed_numeric_literal(divisor) is not None:
            # The compiler multiplies by the float reciprocal of the literal.
            if not b:
                return None
            word = self._mul(left[0], self._encode(1.0 / float(b)))
        elif right[0] == 0:
            return None
        else:
            shifted = self._wrap(left[0] * (1 << self._frac), 2 * self._dw)
            quotient = abs(shifted) // abs(right[0])
            word = self._wrap(quotient if (shifted < 0) == (right[0] < 0) else -quotient, self._dw)
        return word, None if a is None or not b else a / b

    def _exponentiation(self, left: _Operand, power: ast.expr) -> _Operand | None:
        """Apply root, power unit or repeated fixed-point multiplication."""
        try:
            kind, exponent = expr_lut_tables.classify_power(
                power, self._function_lowering, self._bound
            )
        except AuthoredRefusal:
            # Unsupported legacy powers are diagnosed by the emitter.
            return None
        if kind in {"sqrt", "cbrt"}:
            return self._unit(kind, [left])
        if kind == "power":
            return self._power(left, power, exponent)
        assert exponent is not None
        word = left[0]
        for _ in range(int(exponent) - 1):
            word = self._mul(word, left[0])
        return word, None if left[1] is None else left[1] ** int(exponent)

    def _unit(self, kind: str, operands: list[_Operand]) -> _Operand | None:
        """Mirror the selected table or unit, preserving the model's real reference."""
        structured = self._function_lowering == "v2" or kind in expr_lut_tables.EXACT_FUNCTIONS
        if not structured and kind not in GEOMETRY:
            return None
        codes = tuple(self._wrap(word, self._dw) for word, _ in operands)
        if structured:
            word = function_units.evaluate(
                kind, codes[0], self._dw, self._frac, additional_inputs=codes[1:]
            )
        else:
            word = lut_read_int(kind, codes[0], self._dw, self._frac)
        word = self._wrap(word, self._dw)
        try:
            values = [float(value) for _, value in operands if value is not None]
            if len(values) != len(operands):
                return word, None
            if kind == "cbrt":
                real = math.copysign(abs(values[0]) ** (1 / 3), values[0])
            else:
                with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
                    real = float(build_eval_namespace()[kind](*values))
        except (ValueError, OverflowError):
            return word, None
        return word, Fraction(real) if math.isfinite(real) else None

    def _power(self, base: _Operand, node: ast.AST, literal: float | None) -> _Operand | None:
        """Detect a constant power divisor lost to final word rounding."""
        if literal is None:
            exponent = self.evaluate(node)
            if exponent is None:
                return None
            real_exponent = exponent[1]
            exponent_code = self._wrap(exponent[0], self._dw)
        else:
            real_exponent, exponent_code = Fraction(literal), None
        code = power_code(
            self._wrap(base[0], self._dw),
            self._dw,
            self._frac,
            exponent=literal,
            exponent_code=exponent_code,
        )
        if real_exponent is None or base[1] is None:
            return code, None
        try:
            if real_exponent.denominator == 1 and abs(real_exponent) <= 64:
                real = base[1] ** int(real_exponent)
            else:
                real = Fraction(math.pow(float(base[1]), float(real_exponent)))
        except (ValueError, OverflowError, ZeroDivisionError):
            return code, None
        return code, real
