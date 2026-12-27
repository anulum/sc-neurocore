# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Formal overflow proof

"""Overflow proofs for fixed-point expressions.

The proof follows the generated datapath: every name and constant is a word,
every product and quotient is narrowed to a word, and sums are carried at twice
the word width until the next narrowing point. It holds when none of these
values can leave its width for any input inside the given bounds.
"""

from __future__ import annotations

import ast
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
import math

from .signed_literals import literal_reciprocal, signed_numeric_literal
from .verilog_compiler_config import Q88


@dataclass
class Interval:
    """A closed interval [lo, hi] for interval arithmetic."""

    lo: float
    hi: float

    def __add__(self, other: Interval) -> Interval:
        """Add two intervals: [a,b] + [c,d] = [a+c, b+d]."""
        return Interval(self.lo + other.lo, self.hi + other.hi)

    def __sub__(self, other: Interval) -> Interval:
        """Subtract intervals: [a,b] - [c,d] = [a-d, b-c]."""
        return Interval(self.lo - other.hi, self.hi - other.lo)

    def __mul__(self, other: Interval) -> Interval:
        """Multiply intervals: all four products, take min/max."""
        products = [
            self.lo * other.lo,
            self.lo * other.hi,
            self.hi * other.lo,
            self.hi * other.hi,
        ]
        return Interval(min(products), max(products))

    def __truediv__(self, other: Interval) -> Interval:
        """Divide intervals. Raises if divisor contains zero."""
        if other.lo <= 0 <= other.hi:
            return Interval(float("-inf"), float("inf"))
        quotients = [
            self.lo / other.lo,
            self.lo / other.hi,
            self.hi / other.lo,
            self.hi / other.hi,
        ]
        return Interval(min(quotients), max(quotients))

    def __neg__(self) -> Interval:
        """Negate: -[a,b] = [-b, -a]."""
        return Interval(-self.hi, -self.lo)

    def contains(self, lo: float, hi: float) -> bool:
        """Check if this interval is contained within [lo, hi]."""
        return self.lo >= lo and self.hi <= hi


class _IntervalEvaluator(ast.NodeVisitor):
    """Evaluate an AST expression using interval arithmetic.

    Parameters
    ----------
    bounds : Mapping[str, tuple[float, float]]
        Mapping from variable name to (min, max) bounds.
    """

    def __init__(self, bounds: Mapping[str, tuple[float, float]]) -> None:
        self.bounds = bounds

    def visit_BinOp(self, node: ast.BinOp) -> Interval:
        """Evaluate a binary operation on intervals."""
        left: Interval = self.visit(node.left)
        right: Interval = self.visit(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        elif isinstance(node.op, ast.Sub):
            return left - right
        elif isinstance(node.op, ast.Mult):
            return left * right
        elif isinstance(node.op, ast.Div):
            return left / right
        raise ValueError(f"Unsupported op: {type(node.op).__name__}")

    def visit_UnaryOp(self, node: ast.UnaryOp) -> Interval:
        """Evaluate a unary operation on an interval."""
        operand: Interval = self.visit(node.operand)
        if isinstance(node.op, ast.USub):
            return -operand
        if isinstance(node.op, ast.UAdd):
            return operand
        raise ValueError(f"Unsupported unary: {type(node.op).__name__}")

    def visit_Name(self, node: ast.Name) -> Interval:
        """Look up the interval for a variable name."""
        if node.id in self.bounds:
            lo, hi = self.bounds[node.id]
            return Interval(lo, hi)
        raise KeyError(f"No bounds for variable '{node.id}'")

    def visit_Constant(self, node: ast.Constant) -> Interval:
        """Represent a constant as the point interval [c, c]."""
        if not isinstance(node.value, (int, float)):
            raise ValueError(f"Unsupported constant: {node.value!r}")
        v = float(node.value)
        return Interval(v, v)

    def generic_visit(self, node: ast.AST) -> Interval:
        """Raise for unsupported nodes."""
        raise ValueError(f"Unsupported node: {type(node).__name__}")


class _LeavesWidth(Exception):
    """A value of the datapath that can leave the width that holds it.

    Parameters
    ----------
    node : ast.AST
        The part of the expression that computes the value.
    """

    def __init__(self, node: ast.AST) -> None:
        super().__init__()
        self.term = ast.unparse(node)


class _CodeRanges(ast.NodeVisitor):
    """Follow the integer codes of an expression through the generated datapath.

    A result is the inclusive range of codes that the value can take. Products
    and quotients are bounded from below by rounding down and from above by
    rounding up, which covers every product rounding of the emitters.

    Parameters
    ----------
    bounds : Mapping[str, tuple[float, float]]
        Mapping from variable name to (min, max) bounds.
    word : Q88
        Format of the word.
    """

    def __init__(self, bounds: Mapping[str, tuple[float, float]], word: Q88) -> None:
        self.bounds = bounds
        self.scale = 1 << word.fraction
        magnitude = word.data_width - int(word.signed)
        self.word = (-(1 << magnitude) if word.signed else 0, (1 << magnitude) - 1)
        wide = 1 << (2 * word.data_width - 1)
        self.wide = (-wide if word.signed else 0, wide - 1)

    def within(
        self, node: ast.AST, codes: tuple[int, int], width: tuple[int, int]
    ) -> tuple[int, int]:
        """Return ``codes`` when the width holds all of them."""
        if codes[0] < width[0] or codes[1] > width[1]:
            raise _LeavesWidth(node)
        return codes

    def encode(self, node: ast.AST, low: float, high: float) -> tuple[int, int]:
        """Return the codes of the numbers from ``low`` to ``high``, each held by a word."""
        codes = (round(Fraction(low) * self.scale), round(Fraction(high) * self.scale))
        return self.within(node, codes, self.word)

    def narrow(self, node: ast.AST, corners: list[Fraction]) -> tuple[int, int]:
        """Return the codes of a product or quotient after its narrowing to a word."""
        codes = (math.floor(min(corners)), math.ceil(max(corners)))
        return self.within(node, codes, self.word)

    def product(
        self, node: ast.AST, left: tuple[int, int], right: tuple[int, int]
    ) -> tuple[int, int]:
        """Multiply on the wide wire and shift the result back to a word."""
        products = [a * b for a in left for b in right]
        self.within(node, (min(products), max(products)), self.wide)
        return self.narrow(node, [Fraction(value, self.scale) for value in products])

    def quotient(self, node: ast.BinOp, left: tuple[int, int]) -> tuple[int, int]:
        """Divide as the emitters do: by a reciprocal for a literal, else on wide wires."""
        if isinstance(node.right, ast.Constant) and isinstance(node.right.value, (int, float)):
            if node.right.value == 0:
                raise _LeavesWidth(node)
            reciprocal = literal_reciprocal(node.right.value)
            return self.product(node, left, self.encode(node, reciprocal, reciprocal))
        right: tuple[int, int] = self.visit(node.right)
        if right[0] <= 0 <= right[1]:
            raise _LeavesWidth(node)
        low, high = self.within(node, (left[0] * self.scale, left[1] * self.scale), self.wide)
        return self.narrow(node, [Fraction(a, b) for a in (low, high) for b in right])

    def visit_BinOp(self, node: ast.BinOp) -> tuple[int, int]:
        """Return the codes of a sum, a difference, a product or a quotient."""
        left: tuple[int, int] = self.visit(node.left)
        if isinstance(node.op, ast.Div):
            return self.quotient(node, left)
        right: tuple[int, int] = self.visit(node.right)
        if isinstance(node.op, ast.Mult):
            return self.product(node, left, right)
        if isinstance(node.op, ast.Sub):
            right = (-right[1], -right[0])
        return self.within(node, (left[0] + right[0], left[1] + right[1]), self.wide)

    def visit_UnaryOp(self, node: ast.UnaryOp) -> tuple[int, int]:
        """Return the codes of a signed literal or of a value with its sign turned."""
        literal = signed_numeric_literal(node)
        if literal is not None:
            return self.encode(node, literal, literal)
        low, high = self.visit(node.operand)
        if isinstance(node.op, ast.USub):
            low, high = -high, -low
        return self.within(node, (low, high), self.wide)

    def visit_Name(self, node: ast.Name) -> tuple[int, int]:
        """Return the codes of a name inside its bounds."""
        return self.encode(node, *self.bounds[node.id])

    def visit_Constant(self, node: ast.Constant) -> tuple[int, int]:
        """Return the code of a constant."""
        assert isinstance(node.value, (int, float))
        return self.encode(node, node.value, node.value)


@dataclass
class OverflowProofResult:
    """Result of an overflow proof.

    Attributes
    ----------
    proven_safe : bool
        True if no value of the datapath, the result included, can leave the
        width that holds it.
    expr_interval : Interval
        The output interval of the expression in real numbers.
    q_min : float
        Minimum representable value in the Q-format.
    q_max : float
        Maximum representable value in the Q-format.
    margin_lo : float
        How far the expression minimum is from the Q-format minimum (positive = safe).
    margin_hi : float
        How far the expression maximum is from the Q-format maximum (positive = safe).
    limiting_term : str, default=""
        The first part of the expression whose value can leave its width; empty
        when the proof holds. The margins describe the last result only, so they
        can both be positive while a term inside does not fit.
    """

    proven_safe: bool
    expr_interval: Interval
    q_min: float
    q_max: float
    margin_lo: float
    margin_hi: float
    limiting_term: str = ""


@dataclass(frozen=True)
class FixedPointEnvelopeProof:
    """Static fixed-point width proof over conservative Q-code bounds.

    The proof is intended for deployment artefacts that already compute
    conservative absolute output bounds, such as mixed Q8.8/Q16.16 and
    block-floating dense paths.  It does not use realised output cancellation:
    a small output value remains unsafe when the absolute product envelope
    exceeds the signed Q-format capacity.
    """

    proof_kind: str
    output_format: str
    signed: bool
    total_bits: int
    fractional_bits: int
    conservative_safe_bound_code: int
    max_abs_bound_code: int
    min_headroom_code: int
    required_total_bits: int
    required_integer_bits: int
    width_headroom_bits: int
    saturation_required: bool
    static_overflow_proven_safe: bool

    def manifest(self) -> dict[str, int | bool | str]:
        """Return a stable JSON-serialisable proof manifest."""
        return {
            "proof_kind": self.proof_kind,
            "output_format": self.output_format,
            "signed": self.signed,
            "total_bits": self.total_bits,
            "fractional_bits": self.fractional_bits,
            "conservative_safe_bound_code": self.conservative_safe_bound_code,
            "max_abs_bound_code": self.max_abs_bound_code,
            "min_headroom_code": self.min_headroom_code,
            "required_total_bits": self.required_total_bits,
            "required_integer_bits": self.required_integer_bits,
            "width_headroom_bits": self.width_headroom_bits,
            "saturation_required": self.saturation_required,
            "static_overflow_proven_safe": self.static_overflow_proven_safe,
        }


def _required_total_bits_for_bound(abs_bound_code: int, *, signed: bool) -> int:
    """Return the minimum total bit width needed by a non-negative code bound."""
    if abs_bound_code <= 0:
        return 1
    if signed:
        return abs_bound_code.bit_length() + 1
    return abs_bound_code.bit_length()


def prove_fixed_point_envelope(
    bound_codes: Sequence[int],
    *,
    total_bits: int = 32,
    fractional_bits: int = 16,
    signed: bool = True,
) -> FixedPointEnvelopeProof:
    """Prove whether conservative Q-code bounds fit a fixed-point format.

    Parameters
    ----------
    bound_codes : Sequence[int]
        Conservative absolute output bounds in integer Q-code units.  For
        signed formats the function accepts signed codes and proves against
        their absolute magnitudes.  Unsigned formats reject negative codes.
    total_bits : int, default=32
        Total output width, including the sign bit for signed formats.
    fractional_bits : int, default=16
        Fractional precision bits in the Q-format.
    signed : bool, default=True
        Whether the target fixed-point format is signed.

    Returns
    -------
    FixedPointEnvelopeProof
        Fail-closed width proof and saturation requirement.

    Raises
    ------
    TypeError
        If a bound is not an integer.
    ValueError
        If the format has no word, there is no bound, or an unsigned format
        gets a negative one.
    """
    if total_bits <= 0:
        raise ValueError("total_bits must be positive")
    if fractional_bits < 0:
        raise ValueError("fractional_bits must be non-negative")
    if fractional_bits >= total_bits:
        raise ValueError("fractional_bits must be smaller than total_bits")
    if not bound_codes:
        raise ValueError("bound_codes must contain at least one conservative bound")

    normalised_bounds: list[int] = []
    for code in bound_codes:
        if isinstance(code, bool) or not isinstance(code, int):
            raise TypeError("bound_codes must be integer Q-code values")
        if not signed and code < 0:
            raise ValueError("unsigned fixed-point envelope cannot contain negative codes")
        normalised_bounds.append(abs(code) if signed else code)

    max_abs_bound = max(normalised_bounds)
    if signed:
        safe_bound = (1 << (total_bits - 1)) - 1
        integer_floor = 1
        proof_kind = "signed_symmetric_fixed_point_width"
    else:
        safe_bound = (1 << total_bits) - 1
        integer_floor = 0
        proof_kind = "unsigned_fixed_point_width"

    required_total = _required_total_bits_for_bound(max_abs_bound, signed=signed)
    required_integer = max(required_total - fractional_bits, integer_floor)
    width_headroom = total_bits - required_total
    saturation_required = max_abs_bound > safe_bound
    output_format = f"Q{total_bits - fractional_bits}.{fractional_bits}"

    return FixedPointEnvelopeProof(
        proof_kind=proof_kind,
        output_format=output_format,
        signed=signed,
        total_bits=total_bits,
        fractional_bits=fractional_bits,
        conservative_safe_bound_code=safe_bound,
        max_abs_bound_code=max_abs_bound,
        min_headroom_code=safe_bound - max_abs_bound,
        required_total_bits=required_total,
        required_integer_bits=required_integer,
        width_headroom_bits=width_headroom,
        saturation_required=saturation_required,
        static_overflow_proven_safe=not saturation_required,
    )


def _require_ordered(bounds: Mapping[str, tuple[float, float]]) -> None:
    """Refuse bounds that describe no interval of numbers."""
    for name, (low, high) in bounds.items():
        if not (math.isfinite(low) and math.isfinite(high) and low <= high):
            raise ValueError(
                f"bounds of {name!r} must be two finite numbers, the smaller first; got ({low}, {high})"
            )


def prove_no_overflow(
    expr_str: str,
    bounds: dict[str, tuple[float, float]],
    data_width: int = 16,
    fraction: int = 8,
    signed: bool = True,
) -> OverflowProofResult:
    """Prove that no value of a fixed-point expression can leave its width.

    The proof covers the names, the constants, every product and quotient, the
    sums between them and the result, each as the generated datapath holds it.
    It says nothing beyond the expression: for the update of a state, prove the
    update itself, such as ``v + dt * (...)``.

    Parameters
    ----------
    expr_str : str
        Python-syntax arithmetic expression of ``+``, ``-``, ``*`` and ``/``.
    bounds : dict[str, tuple[float, float]]
        Mapping from variable name to (min, max) bounds.
    data_width : int, default=16
        Total bit width.
    fraction : int, default=8
        Fractional bits.
    signed : bool, default=True
        Whether the format is signed. In an unsigned format no value of the
        expression may be negative.

    Returns
    -------
    OverflowProofResult
        Contains ``proven_safe=True`` if the proof succeeds, else the first
        term that can leave its width.

    Raises
    ------
    ValueError
        If the bounds of a variable are not finite or not in order, or the
        expression holds an operation that the proof does not cover.
    KeyError
        If a variable of the expression has no bounds.
    """
    _require_ordered(bounds)
    tree = ast.parse(expr_str, mode="eval")
    result_interval: Interval = _IntervalEvaluator(bounds).visit(tree.body)

    word = Q88(data_width, fraction, signed)
    q_max = word.max_value
    q_min = word.min_value

    margin_lo = result_interval.lo - q_min
    margin_hi = q_max - result_interval.hi

    ranges, limiting_term = _CodeRanges(bounds, word), ""
    try:
        ranges.within(tree.body, ranges.visit(tree.body), ranges.word)
    except _LeavesWidth as leaving:
        limiting_term = leaving.term
    if not limiting_term and not (margin_lo >= 0 and margin_hi >= 0):
        limiting_term = ast.unparse(tree.body)

    return OverflowProofResult(
        proven_safe=not limiting_term,
        expr_interval=result_interval,
        q_min=q_min,
        q_max=q_max,
        margin_lo=margin_lo,
        margin_hi=margin_hi,
        limiting_term=limiting_term,
    )
