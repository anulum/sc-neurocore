# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for the L-ratio

"""The L-ratio against closed forms of the chi-squared distribution."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.analysis.spike_stats.sorting_quality import l_ratio

#: Four points with mean 0 and the unit matrix as covariance: 2 * 1.5 / 3 = 1 on each axis.
_UNIT_CLUSTER = np.sqrt(1.5) * np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])


def test_two_features() -> None:
    """With two features a spike at the distance D counts exp(-D^2 / 2)."""
    noise = np.array([[2.0, 0.0], [0.0, 3.0], [1.0, 1.0]])
    expected = (np.exp(-2.0) + np.exp(-4.5) + np.exp(-1.0)) / 4.0
    # The covariance carries an extra 1e-8 on its diagonal.
    assert l_ratio(_UNIT_CLUSTER, noise, backend="python") == pytest.approx(expected, rel=1e-6)


def test_one_feature() -> None:
    """With one feature the term is the two-sided tail of the normal distribution."""
    cluster = np.array([[-1.0], [0.0], [1.0]])
    # 2 (1 - Phi(2)) = 0.0455003 from a table of the normal distribution.
    ratio = l_ratio(cluster, np.array([[2.0]]), backend="python")
    assert ratio == pytest.approx(0.0455003 / 3.0, rel=1e-5)


def test_noise_at_the_centre_counts_fully() -> None:
    """A noise spike at the centre of the cluster counts 1, whatever the number of features."""
    cluster = np.random.default_rng(0).normal(size=(50, 6))
    noise = np.repeat(cluster.mean(axis=0, keepdims=True), 10, axis=0)
    assert l_ratio(cluster, noise, backend="python") == pytest.approx(10.0 / 50.0, rel=1e-6)


@pytest.mark.parametrize("n_features", [1, 3, 10])
def test_noise_like_the_cluster_counts_one_half(n_features: int) -> None:
    """For noise from the distribution of the cluster the terms are uniform on (0, 1)."""
    rng = np.random.default_rng(1)
    cluster = rng.normal(size=(5000, n_features))
    noise = rng.normal(size=(5000, n_features))
    # Five standard deviations of a mean of 5000 uniform numbers, and as much for the covariance.
    tolerance = 10.0 / np.sqrt(12.0 * 5000)
    assert l_ratio(cluster, noise, backend="python") == pytest.approx(0.5, abs=tolerance)


def test_too_little_data() -> None:
    """One cluster spike or no noise spike gives NaN."""
    assert np.isnan(l_ratio(np.array([[1.0, 2.0]]), np.array([[3.0, 4.0]])))
    assert np.isnan(l_ratio(_UNIT_CLUSTER, np.empty((0, 2))))
