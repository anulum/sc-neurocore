# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for the nearest-neighbour hit rate

"""The nearest-neighbour hit rate against values by hand and by chance."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.analysis.spike_stats.sorting_quality import nn_hit_rate


def test_share_of_the_neighbours() -> None:
    """Two spikes with one of two neighbours in the cluster and two with both give 3/4."""
    cluster = np.array([[0.0], [1.0], [10.0], [11.0]])
    assert nn_hit_rate(cluster, np.array([[0.4]]), k=2) == 0.75


def test_far_noise() -> None:
    """A cluster far from the noise has all neighbours in itself."""
    cluster = np.random.default_rng(7).normal(size=(20, 3))
    assert nn_hit_rate(cluster, cluster + 100.0) == 1.0


def test_noise_like_the_cluster() -> None:
    """For noise from the distribution of the cluster the rate is the share of cluster spikes."""
    rng = np.random.default_rng(8)
    rate = nn_hit_rate(rng.normal(size=(1000, 2)), rng.normal(size=(3000, 2)))
    # Five standard deviations of 1000 shares, each a mean of four draws with the chance 1/4.
    assert rate == pytest.approx(999.0 / 3999.0, abs=5.0 * np.sqrt(0.1875 / 4000.0))


def test_too_small_cluster() -> None:
    """A cluster without k other spikes gives NaN."""
    assert np.isnan(nn_hit_rate(np.zeros((4, 2)), np.ones((10, 2)), k=4))


def test_no_neighbours() -> None:
    """At least one neighbour is needed."""
    with pytest.raises(ValueError, match="k must be at least 1"):
        nn_hit_rate(np.zeros((4, 2)), np.ones((10, 2)), k=0)
