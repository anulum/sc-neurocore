# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the Gaussian naive Bayes decoder

"""Boundaries of the Gaussian naive Bayes decoder between classes of other spread and size."""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from sc_neurocore.analysis.spike_stats.decoding import naive_bayes_decode


def test_the_narrow_class_wins_near_the_common_mean() -> None:
    """Variances 1 and 4 around one mean part at the distance sqrt(8 log(2) / 3)."""
    data, labels = np.array([[-1.0], [1.0], [-2.0], [2.0]]), np.array([3, 3, 5, 5])
    boundary = np.sqrt(8.0 * np.log(2.0) / 3.0)
    for side in (-1.0, 1.0):
        assert naive_bayes_decode(data, labels, np.array([side * (boundary - 0.001)])) == 3
        assert naive_bayes_decode(data, labels, np.array([side * (boundary + 0.001)])) == 5


def test_the_size_of_a_class_is_its_prior_probability() -> None:
    """Six points of mean 0 and two of mean 4 with variance 1 part at 2 + log(6 / 2) / 4."""
    data = np.array([[-1.0], [1.0]] * 3 + [[3.0], [5.0]])
    labels = np.array([0] * 6 + [1] * 2)
    boundary = 2.0 + np.log(3.0) / 4.0
    assert naive_bayes_decode(data, labels, np.array([boundary - 0.001])) == 0
    assert naive_bayes_decode(data, labels, np.array([boundary + 0.001])) == 1


def test_the_features_add_their_logarithms() -> None:
    """The product of normal densities from SciPy and the class sizes decides in 3 dimensions."""
    rng = np.random.default_rng(8)
    sizes, spreads = [12, 30, 18], [0.5, 1.0, 2.0]
    clouds = [rng.normal(index, spreads[index], (sizes[index], 3)) for index in range(3)]
    data, labels = np.vstack(clouds), np.repeat([2, 4, 8], sizes)
    for point in rng.uniform(-3.0, 5.0, size=(100, 3)):
        posterior = [
            len(cloud) * np.prod(norm.pdf(point, cloud.mean(axis=0), cloud.std(axis=0)))
            for cloud in clouds
        ]
        assert naive_bayes_decode(data, labels, point) == [2, 4, 8][int(np.argmax(posterior))]


def test_without_training_points_the_label_is_zero() -> None:
    """There is no class to choose from, and a single class is always chosen."""
    point = np.array([1.0, 2.0])
    assert naive_bayes_decode(np.empty((0, 2)), np.array([]), point) == 0
    assert naive_bayes_decode(np.ones((2, 2)), np.array([7, 7]), point) == 7
