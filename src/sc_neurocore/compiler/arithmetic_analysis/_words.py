# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Signed operation widths and commit policies

"""Track losses at actual datapath conversions while retaining integer bounds."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field, replace

from ..fixed_expression_ranges import Bounds, _product_steps, _quotient_bounds, _wrap
from ..verilog_compiler_config import Q88
from .report import ArithmeticLoss, _signed_bits


def limits(width: int) -> Bounds:
    """Return the signed rails of a word."""
    rail = 1 << (width - 1)
    return -rail, rail - 1


def hull(left: Bounds, right: Bounds) -> Bounds:
    """Enclose either input interval."""
    return min(left[0], right[0]), max(left[1], right[1])


def add(left: Bounds, right: Bounds) -> Bounds:
    """Add without imposing a premature width."""
    return left[0] + right[0], left[1] + right[1]


@dataclass(slots=True)
class Trace:
    """Accumulate observations for a single domain or concrete execution."""

    q: Q88
    losses: list[ArithmeticLoss] = field(default_factory=list)
    unknown: set[str] = field(default_factory=set)
    substep: int = 1
    _codes: dict[float, Bounds] = field(default_factory=dict)
    _comparisons: dict[tuple[ast.expr, ast.expr], bool] = field(default_factory=dict)
    _positions: dict[tuple[str, str, ast.expr, str, bool], int] = field(default_factory=dict)
    # The remaining losses depend on the previous threshold bit, absent from a code box.
    history_start: int | None = None

    @property
    def word(self) -> Bounds:
        """Return the rails of the signed state."""
        return limits(self.q.data_width)

    def constant(self, value: float) -> Bounds:
        """Encode a validated constant with the compiler's nearest-even conversion."""
        if value not in self._codes:
            code = self.q.exact_code(value)
            self._codes[value] = code, code
        return self._codes[value]

    def same(self, left: ast.expr, right: ast.expr) -> bool:
        """Compare each pair of syntax trees once in this analysis."""
        pair = left, right
        if pair not in self._comparisons:
            self._comparisons[pair] = ast.dump(left) == ast.dump(right)
        return self._comparisons[pair]

    def repeated(self, site: Site, operation: str, raw: Bounds) -> bool:
        """Group repeated conversions while keeping interval and point evidence distinct."""
        key = site.location, site.stage, site.node, operation, raw[0] == raw[1]
        index = self._positions.setdefault(key, len(self.losses))
        if index == len(self.losses):
            return False
        first = self.losses[index]
        self.losses[index] = replace(
            first,
            occurrences=first.occurrences + 1,
            peak_required_bits=max(first.peak_required_bits, _signed_bits(raw)),
        )
        return True


@dataclass(frozen=True, slots=True)
class Site:
    """Bind an expression and integration stage to the conversions it performs."""

    trace: Trace
    location: str
    stage: str
    node: ast.expr

    def narrow(
        self,
        raw: Bounds,
        width: int,
        operation: str,
        *,
        policy: str = "wrap",
        product: bool = False,
    ) -> Bounds:
        """Track an actual conversion and return the interval available downstream."""
        lo, hi = limits(width)
        if lo <= raw[0] and raw[1] <= hi:
            return raw
        if policy == "saturate":
            result = (min(hi, max(lo, raw[0])), min(hi, max(lo, raw[1])))
        else:
            result = _wrap(raw, width)
        if self.trace.repeated(self, operation, raw):
            return result
        node = self.node
        self.trace.losses.append(
            ArithmeticLoss(
                self.location,
                self.stage,
                self.trace.substep,
                ast.unparse(node),
                node.lineno,
                node.col_offset,
                node.end_lineno or node.lineno,
                node.end_col_offset or node.col_offset,
                operation,
                policy,
                width,
                self.trace.q.fraction * (2 if product else 1),
                raw,
                result,
                1,
                _signed_bits(raw),
            )
        )
        return result

    def multiply(
        self, left: Bounds, right: Bounds, *, square: bool = False, extra: int = 0
    ) -> Bounds:
        """Check full product, possible rounding carry and post-shift narrowing separately."""
        q = self.trace.q
        width = 2 * q.data_width + extra
        corners = [a * b for a in left for b in right]
        if square:
            corners = [left[0] ** 2, left[1] ** 2]
            if left[0] <= 0 <= left[1]:
                corners.append(0)
        raw = min(corners), max(corners)
        self.narrow(raw, width, "wide product", product=True)
        biased, shifted = _product_steps(raw, width, q.fraction, q.rounding)
        self.narrow(biased, width, "rounding increment", product=True)
        return self.narrow(shifted, q.data_width, "square" if square else "product")

    def divide(self, left: Bounds, right: Bounds) -> Bounds:
        """Check the left shift before a signed quotient rounded towards zero."""
        q = self.trace.q
        if right[0] <= 0 <= right[1]:
            self.trace.unknown.add(f"{self.location} divisor may encode zero")
            return self.trace.word
        dividend = (left[0] << q.fraction, left[1] << q.fraction)
        shifted = self.narrow(dividend, 2 * q.data_width, "dividend shift", product=True)
        quotient = _quotient_bounds(shifted, right)
        return self.narrow(quotient, q.data_width, "quotient")

    def commit(self, bounds: Bounds) -> Bounds:
        """Apply the selected policy at state or event writeback."""
        q = self.trace.q
        return self.narrow(bounds, q.data_width, "writeback", policy=q.overflow)
