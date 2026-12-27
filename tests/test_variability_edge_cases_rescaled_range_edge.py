# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestRescaledRangeEdge from former test_variability_edge_cases.py

"""The rescaled range of short, silent and regular trains."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.analysis.spike_stats.variability import rescaled_range


def test_a_train_shorter_than_four_windows_has_no_exponent() -> None:
    """The smallest window must fit four times."""
    assert np.isnan(rescaled_range(np.zeros(39, dtype=np.int8)))


def test_a_silent_train_has_no_exponent() -> None:
    """Without spread there is nothing to divide the range by."""
    assert np.isnan(rescaled_range(np.zeros(500, dtype=np.int8)))


def test_an_even_growth_has_the_exponent_one() -> None:
    """In ``s`` steps the sum spans ``s**2 / 8`` and the spread is ``s / sqrt(12)``."""
    assert rescaled_range(np.arange(2000), min_window=20) == pytest.approx(1.0, abs=0.01)
