# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Signed arithmetic loss in one transition

"""Public results for the fixed-point transition analysis."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from decimal import Decimal, localcontext
from typing import Literal

from ..fixed_expression_ranges import Bounds


def _signed_bits(bounds: Bounds) -> int:
    """Return the minimum signed width that includes both integer endpoints."""
    low, high = bounds
    return 1 + max(high, -1 - low).bit_length()


@dataclass(frozen=True, slots=True)
class ArithmeticLoss:
    """First loss at a conversion site and statistics over the whole step.

    Attributes
    ----------
    location : str
        Model field containing the expression.
    stage : str
        Integrator or event stage.
    substep : int
        One-based integration substep of the first occurrence.
    expression : str
        Expression responsible for the conversion, normalised from the syntax tree.
    line : int
        First source line in the field, starting at one.
    column : int
        First UTF-8 byte in that line, starting at zero.
    end_line : int
        Last source line in the field.
    end_column : int
        Exclusive end byte on the last line.
    operation : str
        Arithmetic operation at the conversion.
    policy : str
        Handling of an out-of-range value.
    width : int
        Signed width of the destination.
    fraction : int
        Binary point at this boundary. An unshifted product carries twice
        the fractional precision of an input.
    before : Bounds
        Inclusive signed codes before the first such conversion.
    after : Bounds
        Resulting inclusive signed codes at that occurrence.
    occurrences : int
        Number of conversions crossing the rails at this site in the step.
    peak_required_bits : int
        Largest minimum signed width across these conversions.
    """

    location: str
    stage: str
    substep: int
    expression: str
    line: int
    column: int
    end_line: int
    end_column: int
    operation: str
    policy: str
    width: int
    fraction: int
    before: Bounds
    after: Bounds
    occurrences: int
    peak_required_bits: int

    @property
    def required_bits(self) -> int:
        """Return the minimum signed width holding this interval at this binary point."""
        return _signed_bits(self.before)

    def describe(self) -> str:
        """Describe the narrowing in model units, retaining exact codes in the report."""
        scale = 1 << self.fraction

        def units(code: int) -> str:
            """Keep adjacent 64-bit codes distinct even beyond binary64 precision."""
            with localcontext() as context:
                context.prec = len(str(abs(code))) + self.fraction
                return format(Decimal(code) / scale, "f")

        def values(pair: Bounds) -> str:
            """Display codes in real units for this conversion."""
            low, high = pair
            if low == high:
                return units(low)
            return f"[{units(low)}, {units(high)}]"

        detail = (
            f"{self.location}, {self.stage}, substep {self.substep}, {self.expression} "
            f"({self.operation}) changes {values(self.before)} to {values(self.after)} "
            f"by {self.policy} at {self.width} bits. This value needs {self.required_bits} "
            f"signed bits with {self.fraction} fractional bits."
        )
        if self.occurrences > 1:
            detail += (
                f" First of {self.occurrences} occurrences at this site."
                f" The largest needs {self.peak_required_bits} signed bits."
            )
        return detail

    def to_public_dict(self) -> dict[str, object]:
        """Return a JSON-compatible loss with exact decimal codes for wide browser clients."""
        return {
            **asdict(self),
            "before": [str(code) for code in self.before],
            "after": [str(code) for code in self.after],
            "required_bits": self.required_bits,
            "description": self.describe(),
        }


@dataclass(frozen=True, slots=True)
class ArithmeticAnalysis:
    """Summarise one complete model step under the supplied input assumptions.

    Attributes
    ----------
    data_width : int
        Signed state width in bits.
    fraction : int
        Number of fractional bits.
    scope : str
        Either the reset state at zero drive or the requested ranges.
    rounding : str
        Product rounding used before conversion to the destination word.
    overflow : str
        Policy applied at state and event writeback.
    function_lowering : str
        Implementation selected for the function calls.
    param_ports : tuple[str, ...]
        Names of coefficients carried by live input words.
    inputs : dict[str, Bounds]
        Inclusive code bounds of the live inputs.
    next_state : dict[str, Bounds]
        Inclusive code bounds of the committed states.
    losses : tuple[ArithmeticLoss, ...]
        Boundaries where the conservative interval can lose information.
    unknown : tuple[str, ...]
        Operations that prevent a proof, including undefined division.
    witness : dict[str, int]
        A concrete initial state, drive and any parameter ports exhibiting loss.
    witnessed_losses : tuple[ArithmeticLoss, ...]
        Losses on that evaluation alone. An empty trial cannot prove a range.
    wider_bits : int | None
        A wider signed word independently checked on the original code domain
        at unchanged fractional precision, when one was found.
    """

    data_width: int
    fraction: int
    scope: str
    rounding: str
    overflow: str
    function_lowering: str
    param_ports: tuple[str, ...]
    inputs: dict[str, Bounds]
    next_state: dict[str, Bounds]
    losses: tuple[ArithmeticLoss, ...]
    unknown: tuple[str, ...]
    witness: dict[str, int]
    witnessed_losses: tuple[ArithmeticLoss, ...]
    wider_bits: int | None

    @property
    def verdict(self) -> Literal["proven_fit", "possible_loss", "witnessed_loss", "unknown"]:
        """Classify the transition without generalising from a single execution."""
        if self.witnessed_losses:
            return "witnessed_loss"
        if self.unknown:
            return "unknown"
        return "possible_loss" if self.losses else "proven_fit"

    def require_fit(self) -> None:
        """Reject a transition without a proof for the requested domain.

        Raises
        ------
        ValueError
            A conversion can lose value or a required bound is unknown.
        """
        if self.verdict != "proven_fit":
            first = self.witnessed_losses or self.losses
            detail = first[0].describe() if first else self.unknown[0]
            raise ValueError(f"arithmetic fit not proved ({self.verdict}). {detail}")

    def to_public_dict(self) -> dict[str, object]:
        """Project signed codes as decimal strings so JSON clients preserve every bit."""
        return {
            "data_width": self.data_width,
            "fraction": self.fraction,
            "scope": self.scope,
            "rounding": self.rounding,
            "overflow": self.overflow,
            "function_lowering": self.function_lowering,
            "param_ports": list(self.param_ports),
            "verdict": self.verdict,
            "inputs": {k: [str(a), str(b)] for k, (a, b) in self.inputs.items()},
            "next_state": {k: [str(a), str(b)] for k, (a, b) in self.next_state.items()},
            "losses": [item.to_public_dict() for item in self.losses],
            "unknown": list(self.unknown),
            "witness": {k: str(v) for k, v in self.witness.items()},
            "witnessed_losses": [item.to_public_dict() for item in self.witnessed_losses],
            "wider_bits": self.wider_bits,
        }
