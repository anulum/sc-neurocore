# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the linear discriminant decoder

"""Boundaries of the linear discriminant decoder, worked out by hand from two normal classes."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.analysis.spike_stats.decoding import linear_discriminant_decode


def test_the_mean_of_a_class_belongs_to_that_class() -> None:
    """With 1, 2, 3 against 7, 8, 9 each mean is decoded to its own class."""
    data = np.array([[1.0], [2.0], [3.0], [7.0], [8.0], [9.0]])
    labels = np.array([0, 0, 0, 1, 1, 1])
    assert linear_discriminant_decode(data, labels, np.array([2.0])) == 0
    assert linear_discriminant_decode(data, labels, np.array([8.0])) == 1


@pytest.mark.parametrize("shift", [-40.0, 0.0, 1000.0])
def test_classes_of_one_size_part_at_the_midpoint(shift: float) -> None:
    """The boundary between the means 2 and 8 is 5, wherever the origin lies."""
    data = np.array([[1.0], [2.0], [3.0], [7.0], [8.0], [9.0]]) + shift
    labels = np.array([4, 4, 4, 6, 6, 6])
    assert linear_discriminant_decode(data, labels, np.array([4.99 + shift])) == 4
    assert linear_discriminant_decode(data, labels, np.array([5.01 + shift])) == 6


def test_the_larger_class_pushes_the_boundary_away() -> None:
    """Eight points of mean 0 and two of mean 4 with variance 1 part at 2 + log(8 / 2) / 4."""
    data = np.array([[-1.0], [1.0]] * 4 + [[3.0], [5.0]])
    labels = np.array([0] * 8 + [1] * 2)
    boundary = 2.0 + np.log(4.0) / 4.0
    assert linear_discriminant_decode(data, labels, np.array([boundary - 0.001])) == 0
    assert linear_discriminant_decode(data, labels, np.array([boundary + 0.001])) == 1


def test_correlated_features_are_weighed_by_their_common_covariance() -> None:
    """The nearest mean of three classes in the metric of the pooled covariance wins."""
    rng = np.random.default_rng(5)
    mixing = np.array([[2.0, 0.0], [1.8, 0.5]])
    centres = [(0.0, 0.0), (2.0, 3.0), (-3.0, 1.0)]
    clouds = [rng.normal(size=(30, 2)) @ mixing.T + centre for centre in centres]
    data, labels = np.vstack(clouds), np.repeat([10, 20, 30], 30)
    a = b = c = 0.0
    for cloud in clouds:
        for x, y in cloud - cloud.mean(axis=0):
            a, b, c = a + x * x / 90, b + x * y / 90, c + y * y / 90
    for point in rng.uniform(-6.0, 6.0, size=(200, 2)):
        distances = []
        for cloud in clouds:
            x, y = point - cloud.mean(axis=0)
            distances.append((c * x * x - 2.0 * b * x * y + a * y * y) / (a * c - b * b))
        nearest = (int(np.argmin(distances)) + 1) * 10
        assert linear_discriminant_decode(data, labels, point) == nearest


def test_single_points_per_class_give_the_nearest_point() -> None:
    """Without scatter inside the classes the nearest training point decides."""
    data = np.array([[0.0, 0.0], [4.0, 0.0], [0.0, 6.0]])
    labels = np.array([1, 2, 3])
    assert linear_discriminant_decode(data, labels, np.array([1.9, 0.0])) == 1
    assert linear_discriminant_decode(data, labels, np.array([2.1, 0.0])) == 2
    assert linear_discriminant_decode(data, labels, np.array([0.0, 3.1])) == 3


def test_fewer_than_two_classes_leave_no_choice() -> None:
    """The only class is returned whatever the point, and zero without training points."""
    data, point = np.array([[1.0, 2.0], [2.0, 3.0]]), np.array([9.0, 9.0])
    assert linear_discriminant_decode(data, np.array([7, 7]), point) == 7
    assert linear_discriminant_decode(np.empty((0, 2)), np.array([]), point) == 0


def test_a_singular_covariance_is_refused() -> None:
    """One feature given twice with the variance 2^60 leaves no metric between the classes."""
    data = np.array([[-1.0, -1.0], [1.0, 1.0], [-1.0, -1.0], [1.0, 1.0]]) * 2.0**30
    with pytest.raises(ValueError, match="not positive definite"):
        linear_discriminant_decode(data, np.array([0, 0, 1, 1]), np.zeros(2))
