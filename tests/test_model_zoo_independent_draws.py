# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Test that the random parts of a ready network differ

"""Every input and every connection of a ready network is drawn by itself.

Two inputs with one seed are the same train of spikes, and two connections with
one seed between populations of equal sizes are the same matrix. A network with
two such halves computes the same thing twice.
"""

from __future__ import annotations

from collections.abc import Callable
from itertools import combinations

import numpy as np
import pytest

from sc_neurocore.model_zoo import (
    auditory_processing,
    brunel_balanced_network,
    central_pattern_generator,
    cortical_column,
    decision_making_circuit,
    dvs_gesture_classifier,
    mnist_classifier,
    shd_speech_classifier,
    visual_cortex_v1,
    working_memory_circuit,
)
from sc_neurocore.network import Network, PoissonInput

BUILDERS: list[Callable[[], Network]] = [
    auditory_processing,
    brunel_balanced_network,
    central_pattern_generator,
    cortical_column,
    decision_making_circuit,
    dvs_gesture_classifier,
    mnist_classifier,
    shd_speech_classifier,
    visual_cortex_v1,
    working_memory_circuit,
]


@pytest.mark.parametrize("build", BUILDERS, ids=lambda build: build.__name__)
def test_no_input_repeats_another(build: Callable[[], Network]) -> None:
    """The first twenty steps of any two inputs differ in the neurons that both have.

    Inputs of different weights are compared by their numbers of spikes.
    """
    trains = [
        np.array([stimulus.get_current(step, 0.001) for step in range(20)]) / stimulus.weight
        for stimulus in build().stimuli
        if isinstance(stimulus, PoissonInput)
    ]
    for first, second in combinations(trains, 2):
        shared = min(first.shape[1], second.shape[1])
        assert not np.allclose(first[:, :shared], second[:, :shared])


@pytest.mark.parametrize("build", BUILDERS, ids=lambda build: build.__name__)
def test_no_connection_repeats_another(build: Callable[[], Network]) -> None:
    """No two connections between populations of the same sizes hold the same pairs."""
    projections = build().projections
    for first, second in combinations(projections, 2):
        if (first.source.n, first.target.n) == (second.source.n, second.target.n):
            assert not (
                np.array_equal(first.indptr, second.indptr)
                and np.array_equal(first.indices, second.indices)
            )


def test_the_pools_of_a_decision_do_not_mirror_each_other() -> None:
    """The two pools that compete receive different inputs and spike differently."""
    network = decision_making_circuit(n_per_pool=20)
    network.run(0.05, backend="python")
    pool_a, pool_b = network.spike_monitors
    trains_a, trains_b = pool_a.spike_trains, pool_b.spike_trains
    assert pool_a.count > 0
    assert pool_b.count > 0
    assert any(
        not np.array_equal(trains_a[neuron], trains_b[neuron])
        for neuron in trains_a.keys() & trains_b.keys()
    )


def test_a_ready_network_is_the_same_each_time() -> None:
    """The seeds are fixed: two networks of one builder fire at the same steps."""
    counts = []
    for _ in range(2):
        network = visual_cortex_v1(n_orientation=2, n_per_orientation=10)
        network.run(0.05, backend="python")
        counts.append([monitor.count for monitor in network.spike_monitors])
    assert counts[0] == counts[1]
