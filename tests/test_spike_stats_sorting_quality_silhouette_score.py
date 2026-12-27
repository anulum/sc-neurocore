# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for the silhouette score

"""The silhouette score against values by hand and a loop over its definition."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.analysis.spike_stats.sorting_quality import silhouette_score


def test_point_alone_in_its_cluster_counts_zero() -> None:
    """The points 0, 1 and 10 with the last alone give (9/10 + 8/9 + 0) / 3."""
    score = silhouette_score(np.array([[0.0], [1.0], [10.0]]), np.array([0, 0, 1]))
    assert score == pytest.approx((0.9 + 8.0 / 9.0) / 3.0, rel=1e-12)


def test_definition_with_three_clusters() -> None:
    """The score equals a loop over pairs of points, with one cluster of a single point."""
    rng = np.random.default_rng(2)
    points = rng.normal(size=(13, 2))
    labels = [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2]
    total = 0.0
    for i, label in enumerate(labels):
        means = []
        for other in range(3):
            members = [j for j in range(13) if labels[j] == other and j != i]
            distances = [float(np.hypot(*(points[i] - points[j]))) for j in members]
            means.append(sum(distances) / len(distances) if distances else 0.0)
        if labels.count(label) > 1:
            own, nearest = means.pop(label), min(means)
            total += (nearest - own) / max(nearest, own)
    assert silhouette_score(points, np.array(labels)) == pytest.approx(total / 13.0, rel=1e-12)


def test_equal_points() -> None:
    """Points on one spot have no nearest cluster and score 0."""
    assert silhouette_score(np.zeros((4, 2)), np.array([0, 0, 1, 1])) == 0.0


def test_nothing_to_compare() -> None:
    """One point or one cluster scores 0."""
    assert silhouette_score(np.array([[1.0, 2.0]]), np.array([0])) == 0.0
    assert silhouette_score(np.arange(6.0).reshape(3, 2), np.zeros(3)) == 0.0
