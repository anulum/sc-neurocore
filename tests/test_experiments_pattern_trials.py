# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Classification of patterns by firing rates

"""Rates that can be worked out by hand, fresh streams per trial, and the bookkeeping."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.experiments.pattern_trials import (
    TEST_SEED,
    PatternClassification,
    classify_patterns,
    nearest_centroid,
    run_pattern_trials,
)

FULL = (0.1, 0.1, 0.1)
ONES = (1.0, 1.0, 1.0)


def test_rates_follow_from_the_membrane_equation() -> None:
    """Streams of ones without noise give a constant current of 0.1.

    The membrane then moves to 2.5 and reaches the threshold of 1 after n steps with
    2.5 (1 - 0.96 ** n) >= 1, which is 13.
    """
    steps = next(n for n in range(1, 100) if 2.5 * (1 - 0.96**n) >= 1)
    rates = run_pattern_trials(0, FULL, ONES, n_neurons=2, T=100 * steps, n_trials=2, noise_std=0.0)
    assert rates == pytest.approx(np.full((2, 2), 1000 / steps))


def test_every_trial_draws_its_own_streams() -> None:
    """The same call repeats its samples; another trial, class or set gives others."""
    pattern, weights = (0.05, 0.05, 0.05), (0.9, 0.9, 0.9)

    def rates(label: int, trials: int, seed: int = 42) -> np.ndarray:
        return run_pattern_trials(
            label, pattern, weights, n_neurons=3, T=1500, n_trials=trials, base_seed=seed
        )

    three = rates(0, 3)
    assert np.array_equal(rates(0, 2), three[:2])
    samples = np.vstack([three, rates(1, 1), rates(0, 1, TEST_SEED)])
    assert len(np.unique(samples, axis=0)) == 5


def test_the_nearest_centroid_wins_and_a_tie_goes_to_the_first() -> None:
    """Distances are Euclidean over all neurons."""
    centroids = np.array([[0.0, 0.0], [3.0, 4.0], [6.0, 8.0]])
    assert nearest_centroid(np.array([5.0, 7.0]), centroids) == 2
    assert nearest_centroid(np.array([1.5, 2.0]), centroids) == 0


def test_accuracy_and_confusion_count_the_presentations() -> None:
    """Rows are the true classes and columns the given ones."""
    result = PatternClassification(
        centroids=np.zeros((3, 1)),
        labels=np.array([0, 0, 1, 1, 2]),
        predictions=np.array([0, 1, 1, 1, 0]),
    )
    assert result.accuracy == pytest.approx(3 / 5)
    assert result.confusion.tolist() == [[1, 1, 0], [0, 2, 0], [1, 0, 0]]


def test_patterns_with_different_drive_are_told_apart() -> None:
    """A silent and a driven pattern leave no doubt, whichever comes first."""
    for patterns in ((FULL, (0.0, 0.0, 0.0)), ((0.0, 0.0, 0.0), FULL)):
        result = classify_patterns(patterns, ONES, n_train=2, n_test=3, n_neurons=2, T=200)
        assert result.labels.tolist() == [0, 0, 0, 1, 1, 1]
        assert result.accuracy == 1.0
        assert np.array_equal(result.predictions, result.labels)
        silent = patterns.index((0.0, 0.0, 0.0))
        assert result.centroids[silent].tolist() == [0.0, 0.0]
        assert result.centroids[1 - silent].min() > 50.0
