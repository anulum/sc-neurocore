# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestHurstExponentEdge from former test_variability_edge_cases.py

"""The fluctuation analysis for trains with a known exponent, short trains and useless windows."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.analysis.spike_stats.variability import hurst_exponent


def test_a_train_shorter_than_four_windows_has_no_exponent() -> None:
    """The smallest window must fit four times."""
    assert np.isnan(hurst_exponent(np.zeros(39, dtype=np.int8)))


def test_an_even_growth_has_the_exponent_two() -> None:
    """Its sum is a parabola, of which a line leaves a part that grows with the window squared."""
    assert hurst_exponent(np.arange(2000), min_window=20) == pytest.approx(2.0, abs=0.01)


def test_an_alternating_train_has_the_exponent_zero() -> None:
    """Its sum goes up and down by a half and does not wander."""
    assert hurst_exponent(np.arange(2000) % 2, min_window=20) == pytest.approx(0.0, abs=0.01)


@pytest.mark.parametrize("min_window", [2, 1, 0, -4])
def test_a_window_that_a_line_fills_is_refused(min_window: int) -> None:
    """A line fits two steps without a remainder, and a window needs steps at all."""
    with pytest.raises(ValueError, match=f"min_window must be at least 3, got {min_window}"):
        hurst_exponent(np.arange(100) % 2, min_window)
