# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Comparison of the sorting-quality backends with the Python code

"""Comparison of one backend of the two Mahalanobis metrics with the Python code."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.analysis.spike_stats.sorting_quality import isolation_distance, l_ratio

#: Numbers of features: the smallest of each parity, a few more, and as many as wide probes have.
FEATURES = (1, 2, 3, 4, 7, 12, 41)


def assert_backend_agrees(backend: str, n_features: int) -> None:
    """Compare both metrics of a backend with Python, near the cluster and far away from it.

    The L-ratio is compared for noise at one distance at a time, because in a sum the probabilities
    of the far spikes would vanish beside those of the near ones.

    Parameters
    ----------
    backend : str
        Name of the backend. The test is skipped where it is not installed.
    n_features : int
        Number of features of a spike.
    """
    rng = np.random.default_rng(n_features)
    cluster = rng.normal(size=(2 * n_features + 20, n_features))
    noise = rng.normal(size=(2 * n_features + 30, n_features))
    try:
        distance = isolation_distance(cluster, 3.0 + noise, backend=backend)
    except RuntimeError as missing:
        pytest.skip(str(missing))
    wanted = isolation_distance(cluster, 3.0 + noise, backend="python")
    assert distance == pytest.approx(wanted, rel=1e-9)
    for scale in (0.0, 0.5, 1.0, 2.0, 5.0):
        spikes = cluster.mean(axis=0) + scale * noise
        wanted = l_ratio(cluster, spikes, backend="python")
        # Beyond the largest distances the probability is below the smallest number of 64 bits.
        assert l_ratio(cluster, spikes, backend=backend) == pytest.approx(
            wanted, rel=1e-9, abs=1e-300
        )


def assert_backend_needs_data(backend: str) -> None:
    """Check that a backend gives NaN for one cluster spike.

    Parameters
    ----------
    backend : str
        Name of an installed backend.
    """
    one, two = np.zeros((1, 2)), np.ones((2, 2))
    assert np.isnan(isolation_distance(one, two, backend=backend))
    assert np.isnan(l_ratio(one, two, backend=backend))
