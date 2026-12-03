# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Feasible precision search

"""Error bounds and admissible configurations for a Studio precision search."""

from __future__ import annotations

from math import inf, log2, nextafter
from typing import NamedTuple

import numpy as np


def _quantization_error_bound(sensitivity: float, bits: int) -> float:
    """Return a conservative fixed-point quantization error bound."""
    levels: int = max(1, 2**bits - 1)
    return float(sensitivity) * 0.5 / levels


def _hoeffding_radius(length: int, confidence: float) -> float:
    """Return the Hoeffding radius for a stochastic bitstream length."""
    if length < 1:
        raise ValueError("length must be positive")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must satisfy 0.0 < confidence < 1.0")
    delta = 1.0 - confidence
    return float(np.sqrt(-np.log(delta / 2.0) / (2.0 * length)))


class PrecisionTargetUnreachable(ValueError):
    """Report the smallest achievable aggregate target under the stated row budget."""

    def __init__(self, target: float, nearest: float) -> None:
        """Record error bounds as fractions for both Python and HTTP consumers."""
        self.target = target
        self.nearest = nearest
        percent = nearest * 100
        self.nearest_percent = nextafter(percent, inf) if percent / 100 < nearest else percent
        super().__init__(
            f"Requested error target {target * 100:.8g}% is unreachable. "
            f"The nearest achievable target is {self.nearest_percent}%."
        )

    def to_public_detail(self) -> dict[str, float | str]:
        """Expose the requested and achievable targets in the API's percentage units."""
        return {
            "code": "precision_target_unreachable",
            "message": (
                f"{self} A larger max_length or max_bits can lower the achievable "
                "bound within the supported hardware limits."
            ),
            "target_error_percent": self.target * 100,
            "nearest_achievable_target_percent": self.nearest_percent,
        }


class _PrecisionChoice(NamedTuple):
    """A candidate width and length with unit-sensitivity error terms."""

    width: int
    length: int
    quantization: float
    stochastic: float


def _precision_choices(
    min_bits: int, max_bits: int, min_length: int, max_length: int, confidence: float
) -> list[_PrecisionChoice]:
    """Order the allowed hardware plans by estimated cost, bound, width and length."""
    lengths = {max_length}
    length = 1 << (min_length - 1).bit_length()
    while length <= max_length:
        lengths.add(length)
        length *= 2
    radii = {length: _hoeffding_radius(length, confidence) for length in lengths}
    choices = [
        _PrecisionChoice(width, length, _quantization_error_bound(1.0, width), radius)
        for width in range(min_bits, max_bits + 1)
        for length, radius in radii.items()
    ]
    return sorted(
        choices,
        key=lambda p: (p.width * log2(p.length), p.quantization + p.stochastic, p.width, p.length),
    )
