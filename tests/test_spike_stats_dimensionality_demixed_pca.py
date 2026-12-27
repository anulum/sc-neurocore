# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the demixed principal component analysis

"""Demixed components against the regression of Kobak et al. (2016) and closed solutions."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sc_neurocore.analysis.spike_stats.dimensionality import demixed_pca


def _conditions(counts: np.ndarray[Any, Any]) -> dict[int, list[np.ndarray[Any, Any]]]:
    """Name the conditions of an array of counts, one train per neuron and one step per bin.

    Parameters
    ----------
    counts : np.ndarray[Any, Any]
        Spike counts, shape ``(n_neurons, n_conditions, n_bins)``.

    Returns
    -------
    dict[int, list[np.ndarray[Any, Any]]]
        The trains of every condition.
    """
    return {c: list(counts[:, c]) for c in range(counts.shape[1])}


def test_two_opposite_neurons_carry_the_condition_in_their_difference() -> None:
    """Counts (2, 0) and (0, 2) have one component of length sqrt(2) with all the variance."""
    trains = _conditions(np.array([[[2], [0]], [[0], [2]]]))
    projected, explained = demixed_pca(trains, n_components=1, bin_size=1)
    assert projected.shape == (1, 2, 1)
    np.testing.assert_allclose(np.abs(projected), np.sqrt(2.0), rtol=1e-12)
    assert projected.sum() == pytest.approx(0.0, abs=1e-12)
    np.testing.assert_allclose(explained, [1.0], rtol=1e-12)


def test_the_time_course_of_all_conditions_stays_out() -> None:
    """Counts a s(t) + b c along oblique axes a and b give |b| c at every time."""
    time, condition = np.array([0, 3, 1]), np.array([0, 1])
    counts = np.array([a * time + b * condition[:, None] for a, b in ((3, 1), (1, 2))])
    projected, explained = demixed_pca(_conditions(counts), n_components=1, bin_size=1)
    expected = np.sqrt(5.0) * np.array([[-0.5] * 3, [0.5] * 3])
    np.testing.assert_allclose(projected[0], expected, rtol=1e-12)
    # |X_c|^2 = 6 (1 + 4) / 4 and |X_t|^2 = 2 (9 + 1) (0 + 9 + 1 - 16 / 3).
    np.testing.assert_allclose(explained, [7.5 / (7.5 + 20 * 14 / 3)], rtol=1e-12)


@pytest.mark.parametrize("copies", [0, 2])
def test_random_counts_follow_the_three_steps_of_the_paper(copies: int) -> None:
    """The regression on the pseudoinverse and its singular vectors give the same components."""
    rng = np.random.default_rng(16)
    counts = rng.poisson(rng.uniform(1.0, 6.0, size=(5, 4, 1)), size=(5, 4, 30))
    # Neurons given twice make the covariance of the neurons singular.
    counts = np.concatenate([counts, counts[:copies]])
    n_neurons = counts.shape[0]
    x = counts.reshape(n_neurons, -1) - counts.mean(axis=(1, 2))[:, None]
    x_condition = (counts - counts.mean(axis=1, keepdims=True)).reshape(n_neurons, -1)
    regression = x_condition @ np.linalg.pinv(x)
    encoder = np.linalg.svd(regression @ x)[0][:, :3]
    decoder = encoder.T @ regression
    projected, explained = demixed_pca(_conditions(counts), n_components=3, bin_size=1)
    for k in range(3):
        wanted = (decoder[k] @ x).reshape(4, 30)
        sign = np.sign(np.sum(projected[k] * wanted))
        np.testing.assert_allclose(projected[k], sign * wanted, atol=1e-9)
        rest = x - np.outer(encoder[:, k], decoder[k] @ x)
        assert explained[k] == pytest.approx(1.0 - np.sum(rest**2) / np.sum(x**2), abs=1e-12)


def test_steps_are_counted_in_bins_of_the_shortest_train() -> None:
    """Three steps per bin and trains of 6 to 8 steps give two bins, in the order of the names."""
    long, short = np.array([1, 1, 1, 0, 0, 0, 1, 1]), np.array([0, 0, 0, 0, 0, 0])
    first, explained = demixed_pca({7: [long], 2: [short]}, n_components=3, bin_size=3)
    assert first.shape == (1, 2, 2) and explained.shape == (1,)
    assert first[0, 0, 0] < first[0, 1, 0]


def test_conditions_without_neurons_are_left_out() -> None:
    """Fewer than two conditions with trains give empty arrays, two others a result."""
    train = np.array([1, 0, 1, 1])
    for trains in ({}, {0: [train]}, {0: [train], 1: []}):
        projected, explained = demixed_pca(trains, bin_size=1)
        assert projected.size == 0 and explained.size == 0
    projected, _ = demixed_pca({0: [train], 1: [], 2: [1 - train]}, bin_size=1)
    assert projected.shape == (1, 2, 4)


def test_counts_that_never_change_have_no_components() -> None:
    """Without variance the projection and its share are zero."""
    projected, explained = demixed_pca(_conditions(np.ones((2, 2, 3))), bin_size=1)
    np.testing.assert_array_equal(projected, np.zeros((2, 2, 3)))
    np.testing.assert_array_equal(explained, [0.0, 0.0])


def test_conditions_with_other_neurons_and_unknown_backends_are_refused() -> None:
    """Two trains against one cannot belong to the same neurons."""
    train = np.array([1, 0, 1])
    with pytest.raises(ValueError, match=r"same neurons, got \[2, 1\] trains"):
        demixed_pca({0: [train, train], 1: [train]})
    with pytest.raises(ValueError, match="'cuda' is not available"):
        demixed_pca({0: [train], 1: [train]}, backend="cuda")
