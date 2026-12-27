# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestLvrEdge from former test_variability_edge_cases.py

"""The revised local variation LvR against values by hand and the plain local variation."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.analysis.spike_stats.variability import local_variation, lvr


def _train(*intervals: int) -> np.ndarray[tuple[int]]:
    """Return a train with these intervals in steps."""
    train = np.zeros(sum(intervals) + 1)
    train[np.cumsum((0, *intervals))] = 1.0
    return train


def test_the_refractoriness_constant_is_5_ms() -> None:
    """Intervals of 10 and 30 ms give 3 (1 - 4 300 / 1600) (1 + 20 / 40) = 1.125."""
    train = _train(10, 30)
    assert lvr(train) == pytest.approx(1.125)
    assert lvr(train, refractoriness_ms=2.0) == pytest.approx(0.9)
    # Steps of 0.5 ms halve the intervals but not the constant: 3 / 4 (1 + 20 / 20).
    assert lvr(train, dt=0.0005) == pytest.approx(1.5)


def test_lvr_is_the_mean_over_the_pairs_of_neighbours() -> None:
    """The equal intervals 30 and 30 add a pair with 0 to the pair with 1.125."""
    assert lvr(_train(10, 30, 30)) == pytest.approx(0.5625)


def test_without_refractoriness_lvr_is_the_local_variation() -> None:
    """At R = 0 a random train gives LV of Shinomoto et al. 2003, computed by its own formula."""
    train = (np.random.default_rng(2).random(3000) < 0.05).astype(np.int8)
    assert lvr(train, refractoriness_ms=0.0) == pytest.approx(local_variation(train))


def test_lvr_needs_two_intervals() -> None:
    """A silent train and a train with one interval have no value."""
    assert np.isnan(lvr(np.zeros(50)))
    assert np.isnan(lvr(_train(10)))
