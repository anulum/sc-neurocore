# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Focused free-test suite (distance) from former test_spike_stats_toolkit_edge_contracts.py

"""Edge contracts of the edit distances between spike trains, and the GPFA transform of no trains."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.analysis.spike_stats.distance import (
    earth_movers_distance,
    generalized_victor_purpura,
    multi_neuron_victor_purpura,
    victor_purpura_distance,
)
from sc_neurocore.analysis.spike_stats.gpfa import gpfa_transform


def test_a_silent_train_is_as_far_as_the_other_has_spikes() -> None:
    """Every spike of the other train is deleted or inserted at the cost 1."""
    silent, two = np.array([]), np.array([0.1, 0.2])
    for distance in (victor_purpura_distance, generalized_victor_purpura):
        assert distance(two, silent) == 2.0
        assert distance(silent, two) == 2.0


def test_a_spike_is_shifted_while_that_is_cheaper_than_two_edits() -> None:
    """A shift costs its length times the rate, but never more than a deletion and an insertion."""
    shifted = np.array([0.1]), np.array([0.102])
    assert victor_purpura_distance(*shifted, cost_per_s=100.0) == pytest.approx(0.2)
    assert victor_purpura_distance(*shifted, cost_per_s=5000.0) == 2.0
    assert generalized_victor_purpura(*shifted) == pytest.approx(2.0)
    assert generalized_victor_purpura(*shifted, cost_func=lambda d: 5.0 * abs(d)) == pytest.approx(
        0.01
    )


def test_the_matrix_of_edit_distances() -> None:
    """Each pair has its distance and each train none to itself."""
    trains = [np.array([0.1, 0.2]), np.array([0.1, 0.25]), np.array([])]
    matrix = multi_neuron_victor_purpura(trains, cost_per_s=10.0)
    np.testing.assert_allclose(matrix, [[0.0, 0.5, 2.0], [0.5, 0.0, 2.0], [2.0, 2.0, 0.0]])


def test_the_earth_has_to_move_as_far_as_the_spikes_are_apart() -> None:
    """One spike 0.6 s later moves everything by 0.6 s; a silent train has nothing to move."""
    moved = earth_movers_distance(np.array([0.15]), np.array([0.75]), n_bins=10)
    assert moved == pytest.approx(0.6)
    assert earth_movers_distance(np.array([]), np.array([]), n_bins=10) == 0.0


def test_gpfa_transform_empty() -> None:
    """The GPFA transform of no trains is empty."""
    params = {
        "C": np.zeros((0, 2)),
        "d": np.array([]),
        "R": np.array([]),
        "tau": np.array([10.0, 10.0]),
    }
    assert gpfa_transform([], params).size == 0
