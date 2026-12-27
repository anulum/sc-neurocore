# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the population vector decoder

"""Directions of the population vector for counts with a cosine tuning, worked out by hand."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sc_neurocore.analysis.spike_stats.decoding import population_vector_decode


def _trains(counts: list[list[int]], window: int) -> list[np.ndarray[Any, Any]]:
    """Give every neuron a row of windows that start with the wanted number of spikes.

    Parameters
    ----------
    counts : list[list[int]]
        Spike count of every neuron (rows) in every window (columns).
    window : int
        Number of time steps per window.

    Returns
    -------
    list[np.ndarray[Any, Any]]
        One train of zeros and ones per neuron.
    """
    return [
        np.concatenate([np.arange(window) < count for count in row]).astype(np.int8)
        for row in counts
    ]


def test_baselines_do_not_vote() -> None:
    """Counts 15 and 10 over baselines of 10 at 0 and 90 degrees point to 0 degrees."""
    decoded = population_vector_decode(
        _trains([[15], [10]], 20), np.array([0.0, np.pi / 2]), 20, np.array([10.0, 10.0])
    )
    np.testing.assert_allclose(decoded, [0.0], atol=1e-12)


def test_a_cosine_tuning_gives_back_the_direction() -> None:
    """Changes of 4 and 3 spikes along two orthogonal axes point to atan2(3, 4)."""
    trains = _trains([[14, 6], [23, 17]], 30)
    directions, baseline = np.array([0.0, np.pi / 2]), np.array([10.0, 20.0])
    decoded = population_vector_decode(trains, directions, 30, baseline)
    np.testing.assert_allclose(decoded, [np.arctan2(3, 4), np.arctan2(-3, -4)], rtol=1e-12)


def test_equal_baselines_cancel_for_evenly_spread_directions() -> None:
    """Four neurons 90 degrees apart need no baseline when it is 10 spikes for each."""
    trains = _trains([[14], [13], [6], [7]], 20)
    directions = np.arange(4) * np.pi / 2
    expected = [np.arctan2(3, 4)]
    np.testing.assert_allclose(population_vector_decode(trains, directions, 20), expected)
    decoded = population_vector_decode(trains, directions, 20, np.full(4, 10.0))
    np.testing.assert_allclose(decoded, expected)


def test_only_complete_windows_of_the_shortest_train_count() -> None:
    """Trains of 100 and 119 steps hold two windows of 50 steps, one of 20 steps none."""
    directions = np.array([0.0, np.pi / 2])
    decoded = population_vector_decode([np.ones(100), np.ones(119)], directions)
    np.testing.assert_allclose(decoded, [np.pi / 4, np.pi / 4])
    assert population_vector_decode([np.ones(20), np.ones(100)], directions).size == 0
    assert population_vector_decode([], np.array([])).size == 0


def test_a_window_without_spikes_has_the_angle_zero() -> None:
    """The vector of a silent population vanishes and its angle is given as zero."""
    decoded = population_vector_decode([np.zeros(10), np.zeros(10)], np.array([1.0, 2.0]), 5)
    np.testing.assert_array_equal(decoded, [0.0, 0.0])
    np.testing.assert_array_equal(population_vector_decode([np.zeros(5)], np.array([np.pi]), 5), 0)


def test_every_train_needs_its_direction_and_its_baseline() -> None:
    """A missing direction, a surplus baseline or a window of no steps is refused."""
    trains = [np.ones(10), np.ones(10)]
    with pytest.raises(ValueError, match="2 trains need as many"):
        population_vector_decode(trains, np.array([0.0]), 5)
    with pytest.raises(ValueError, match="got 2 and 3"):
        population_vector_decode(trains, np.array([0.0, 1.0]), 5, np.ones(3))
    with pytest.raises(ValueError, match="at least one time step"):
        population_vector_decode(trains, np.array([0.0, 1.0]), 0)
