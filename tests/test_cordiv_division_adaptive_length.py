# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestAdaptiveLength from former test_cordiv_division.py

"""Focused suite: TestAdaptiveLength from former test_cordiv_division.py."""

from __future__ import annotations

import numpy as np
import pytest
from sc_neurocore.utils.bitstreams import (
    adaptive_length,
    sc_divide,
)


class TestAdaptiveLength:
    """Choosing the bitstream length for CORDIV division."""

    def test_returns_positive_int(self) -> None:
        """The length is a positive integer."""
        L = adaptive_length(0.5, epsilon=0.01, confidence=0.95)
        assert isinstance(L, int)
        assert L > 0

    def test_tighter_bound_needs_longer(self) -> None:
        """A tighter error bound needs a longer stream."""
        L1 = adaptive_length(0.5, epsilon=0.1, confidence=0.95)
        L2 = adaptive_length(0.5, epsilon=0.01, confidence=0.95)
        assert L2 > L1

    def test_higher_confidence_needs_longer(self) -> None:
        """Higher confidence needs a longer stream."""
        L1 = adaptive_length(0.5, epsilon=0.05, confidence=0.90)
        L2 = adaptive_length(0.5, epsilon=0.05, confidence=0.99)
        assert L2 > L1

    def test_respects_min_length(self) -> None:
        """The length is at least the minimum."""
        L = adaptive_length(0.5, epsilon=0.5, confidence=0.5, min_length=64)
        assert L >= 64

    def test_respects_max_length(self) -> None:
        """The length is at most the maximum."""
        with pytest.warns(RuntimeWarning, match="max_length=1024 is too short"):
            L = adaptive_length(0.5, epsilon=0.001, confidence=0.999, max_length=1024)
        assert L == 1024

    def test_hoeffding_formula(self) -> None:
        """L >= ln(2/delta) / (2*eps^2) for Hoeffding bound."""
        eps = 0.05
        delta = 0.05  # 95% confidence
        expected_min = np.log(2.0 / delta) / (2.0 * eps**2)
        L = adaptive_length(0.5, epsilon=eps, confidence=0.95, max_length=100000)
        assert int(expected_min) - 1 <= L, f"L={L} < Hoeffding {expected_min:.0f}"

    @pytest.mark.parametrize(("density", "factor"), [(0.5, 3), (0.25, 7), (0.125, 15)])
    def test_a_quotient_spreads_as_far_as_the_page_of_the_divider_says(
        self, density: float, factor: int
    ) -> None:
        """The variance of the quotient is (2 - d) / d times that of independent bits."""
        assert factor == (2.0 - density) / density
        length, runs, quotient = 1024, 200, 0.5
        shared = np.random.default_rng(7).random((runs, length))
        found = [
            sc_divide(row < quotient * density, row < density).mean() - quotient for row in shared
        ]
        spread = float(np.mean(np.square(found))) * length / (quotient * (1.0 - quotient))
        # 200 runs know a variance to 10 %; the seed is fixed, three times that is the room.
        assert spread == pytest.approx(factor, rel=0.3)
