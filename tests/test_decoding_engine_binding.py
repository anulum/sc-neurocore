# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The engine's decoders against the Python functions

"""Directions, stimuli and classes decoded by the compiled engine against the Python functions."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.analysis import spike_stats
from tests.engine_requirement import require_engine

engine = require_engine()


@pytest.mark.parametrize("window", [1, 7, 50])
def test_population_vectors_have_the_values_of_python(window: int) -> None:
    """Trains of different length decode to the same angles with and without baselines."""
    rng = np.random.default_rng(window)
    trains = [rng.integers(0, 3, size, dtype=np.int32) for size in (400, 411, 430, 402)]
    directions = rng.uniform(-np.pi, np.pi, 4)
    for baseline in (None, rng.uniform(0.0, 2.0 * window, 4)):
        python = spike_stats.population_vector_decode(trains, directions, window, baseline)
        got = engine.py_population_vector_decode(trains, directions, window, baseline)
        assert got.shape == (400 // window,)
        np.testing.assert_allclose(got, python, rtol=1e-9, atol=1e-12)


def test_windows_without_spikes_and_missing_trains() -> None:
    """A silent neuron with the direction pi gives zero, and no trains give no angles."""
    silent, directions = [np.zeros(10, dtype=np.int32)], np.array([np.pi])
    for decode in (spike_stats.population_vector_decode, engine.py_population_vector_decode):
        np.testing.assert_array_equal(decode(silent, directions, 5), [0.0, 0.0])
        assert decode(silent, directions).size == 0
        assert decode([], np.array([])).size == 0


def test_stimuli_have_the_index_of_python() -> None:
    """Random Poisson counts decode to the same stimulus with and without prior."""
    rng = np.random.default_rng(21)
    for _ in range(100):
        means = rng.uniform(0.0, 4.0, size=(6, 5))
        counts = rng.poisson(means[rng.integers(6)]).astype(np.float64)
        prior = rng.dirichlet(np.ones(6))
        flat = means.ravel()
        likely = spike_stats.maximum_likelihood_decode(counts, means)
        assert engine.py_maximum_likelihood_decode(counts, flat, 6, 5) == likely
        assert engine.py_bayesian_decode(counts, flat, 6, 5) == likely
        probable = spike_stats.bayesian_decode(counts, means, prior)
        assert engine.py_bayesian_decode(counts, flat, 6, 5, prior) == probable


def test_the_first_of_equal_stimuli_wins() -> None:
    """Stimuli with one tuning and one probability decode to the lowest index in both."""
    counts, means = np.array([2.0, 3.0]), np.full((9, 2), 2.5)
    prior = np.array([0.0, 0.0, 0.2, 0.2, 0.2, 0.2, 0.2, 0.0, 0.0])
    assert spike_stats.bayesian_decode(counts, means) == 0
    assert engine.py_bayesian_decode(counts, means.ravel(), 9, 2) == 0
    assert spike_stats.bayesian_decode(counts, means, prior) == 2
    assert engine.py_bayesian_decode(counts, means.ravel(), 9, 2, prior) == 2


def test_classes_have_the_label_of_python() -> None:
    """Three clouds of different size and spread decode to the same labels at random points."""
    rng = np.random.default_rng(34)
    sizes = [15, 40, 25]
    clouds = [rng.normal(2.0 * i, 1.0 + i, (size, 4)) for i, size in enumerate(sizes)]
    data, labels = np.vstack(clouds), np.repeat(np.array([-3, 5, 90], dtype=np.int64), sizes)
    shuffled = rng.permutation(80)
    data, labels = data[shuffled], labels[shuffled]
    seen = set()
    for point in rng.uniform(-4.0, 8.0, size=(200, 4)):
        wanted = spike_stats.linear_discriminant_decode(data, labels, point)
        assert engine.py_linear_discriminant_decode(data.ravel(), 80, 4, labels, point) == wanted
        seen.add(wanted)
        wanted = spike_stats.naive_bayes_decode(data, labels, point)
        assert engine.py_naive_bayes_decode(data.ravel(), 80, 4, labels, point) == wanted
    assert seen == {-3, 5, 90}


def test_training_data_without_choice() -> None:
    """No points give zero, one class its label and points without features the largest class."""
    point, nothing = np.zeros(2), np.array([])
    none, one = np.array([], dtype=np.int64), np.array([6, 6], dtype=np.int64)
    several = np.array([4, 7, 7], dtype=np.int64)
    pairs = [
        (spike_stats.linear_discriminant_decode, engine.py_linear_discriminant_decode),
        (spike_stats.naive_bayes_decode, engine.py_naive_bayes_decode),
    ]
    for python, rust in pairs:
        assert python(np.empty((0, 2)), none, point) == rust(nothing, 0, 2, none, point) == 0
        assert python(np.ones((2, 2)), one, point) == rust(np.ones(4), 2, 2, one, point) == 6
        assert python(np.empty((3, 0)), several, nothing) == 7
        assert rust(nothing, 3, 0, several, nothing) == 7


def test_unusable_input_is_refused_with_the_message_of_python() -> None:
    """Missing directions, empty windows, empty tables and singular data name their reason."""
    trains = [np.ones(10, dtype=np.int32)] * 2
    directions, three = np.array([0.0, 1.0]), np.ones(3)
    for decode in (spike_stats.population_vector_decode, engine.py_population_vector_decode):
        with pytest.raises(ValueError, match="2 trains need as many .* got 3 and 2"):
            decode(trains, three, 5)
        with pytest.raises(ValueError, match="2 trains need as many .* got 2 and 3"):
            decode(trains, directions, 5, three)
        with pytest.raises(ValueError, match="window must be at least one time step, got 0"):
            decode(trains, directions, 0)
    with pytest.raises(ValueError, match="must hold at least one stimulus"):
        spike_stats.bayesian_decode(np.ones(2), np.empty((0, 2)))
    with pytest.raises(ValueError, match="must hold at least one stimulus"):
        engine.py_bayesian_decode(np.ones(2), np.array([]), 0, 2)
    with pytest.raises(ValueError, match="prior must contain at least 2 elements"):
        engine.py_bayesian_decode(np.ones(2), np.ones(4), 2, 2, np.ones(1))
    data = np.array([[-1.0, -1.0], [1.0, 1.0], [-1.0, -1.0], [1.0, 1.0]]) * 2.0**30
    labels = np.array([0, 0, 1, 1], dtype=np.int64)
    with pytest.raises(ValueError, match="common covariance of the classes is not positive"):
        spike_stats.linear_discriminant_decode(data, labels, np.zeros(2))
    with pytest.raises(ValueError, match="common covariance of the classes is not positive"):
        engine.py_linear_discriminant_decode(data.ravel(), 4, 2, labels, np.zeros(2))
