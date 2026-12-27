# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for the sensitivity index of two clusters

"""The sensitivity index against values by hand."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.analysis.spike_stats.sorting_quality import d_prime


def test_unequal_spreads() -> None:
    """Means 10 apart with the variances 1 and 9 give 10 / sqrt(5)."""
    a, b = np.array([[-1.0], [1.0]]), np.array([[7.0], [13.0]])
    assert d_prime(a, b) == pytest.approx(10.0 / np.sqrt(5.0), rel=1e-12)


def test_only_the_spread_along_the_line_of_the_means_counts() -> None:
    """A large spread across the line between the means changes nothing."""
    a = np.array([[-1.0, 50.0], [1.0, -50.0], [-1.0, -50.0], [1.0, 50.0]])
    b = a + np.array([4.0, 0.0])
    assert d_prime(a, b) == pytest.approx(4.0, rel=1e-12)


def test_equal_means() -> None:
    """A cluster is not apart from itself."""
    data = np.random.default_rng(3).normal(size=(10, 2))
    assert d_prime(data, data) == 0.0


def test_clusters_without_spread() -> None:
    """Two different points are infinitely many standard deviations apart."""
    assert d_prime(np.ones((5, 2)), np.full((5, 2), 2.0)) == np.inf


@pytest.mark.filterwarnings("error")
def test_a_cluster_without_points() -> None:
    """There is no mean to measure a distance from."""
    points, none = np.ones((5, 2)), np.empty((0, 2))
    assert np.isnan(d_prime(points, none))
    assert np.isnan(d_prime(none, points))
