# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestSpikeGraphConv from former test_spike_gnn.py

"""Test one round of spike messages on a graph."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.spike_gnn import SpikeGraphConv

#: Two nodes that hear one another, and a third one alone.
PAIR = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])


def convolution(weight: float, seed: int = 42) -> SpikeGraphConv:
    """Give a round with one feature, one neuron for each node and a known weight."""
    layer = SpikeGraphConv(in_features=1, out_features=1, seed=seed)
    layer.W[:] = weight
    return layer


def test_a_neuron_adds_up_the_spikes_of_its_neighbour() -> None:
    """A spike in every step with a weight of 0.5 fires the neuron in the steps 3, 5 and 7."""
    sender = np.array([[1.0], [0.0], [1.0]])
    counts = [convolution(0.5).forward(sender, PAIR, T=steps)[1, 0] for steps in range(1, 9)]
    assert counts == [0, 0, 1, 1, 2, 2, 3, 3]


def test_a_node_hears_its_neighbours_and_not_itself() -> None:
    """Of the three nodes only the neighbour of the sender fires."""
    counts = convolution(1.0).forward(np.array([[1.0], [0.0], [1.0]]), PAIR, T=20)
    np.testing.assert_array_equal(counts[:, 0], [0, 20, 0])


def test_the_neighbours_are_averaged() -> None:
    """One sender among four neighbours gives a quarter of the drive of four."""
    graph = np.zeros((5, 5))
    graph[0, 1:] = 1
    one, four = np.zeros((5, 1)), np.ones((5, 1))
    one[1] = 1.0
    assert convolution(1.0).forward(four, graph, T=40)[0, 0] == 40
    assert 5 <= convolution(1.0).forward(one, graph, T=40)[0, 0] <= 10


def test_a_feature_is_the_probability_of_a_spike() -> None:
    """With a weight of 1 every spike that arrives fires, so the count shows how many were sent."""
    features = np.array([[0.25], [0.75], [0.0]])
    counts = convolution(1.0).forward(features, PAIR, T=2000)[:, 0]
    assert counts[0] == pytest.approx(1500, abs=80)
    assert counts[1] == pytest.approx(500, abs=80)


def test_a_feature_outside_zero_to_one_counts_as_the_nearest_limit() -> None:
    """A feature of 5 sends one spike in every step, a negative one none."""
    counts = convolution(1.0).forward(np.array([[5.0], [-1.0], [0.0]]), PAIR, T=10)
    np.testing.assert_array_equal(counts[:, 0], [0, 10, 0])


def test_a_negative_weight_keeps_a_neuron_silent() -> None:
    """Inhibition lowers the potential and never fires."""
    assert not convolution(-1.0).forward(np.ones((3, 1)), PAIR, T=20).any()


def test_a_layer_with_its_defaults_fires_and_tells_nodes_apart() -> None:
    """On a random graph the default threshold lets the neurons answer to the features."""
    rng = np.random.default_rng(42)
    graph = (rng.random((20, 20)) < 0.3).astype(float)
    counts = SpikeGraphConv(16, 8).forward(rng.random((20, 16)), graph)
    assert counts.shape == (20, 8)
    assert 0.5 < counts.mean() < 8
    assert len(np.unique(counts, axis=0)) > 10


def test_the_seed_decides_the_spikes_that_are_sent() -> None:
    """The same layer repeats its counts; one with the same weight and another seed does not."""
    features = np.full((3, 1), 0.5)
    first = convolution(1.0, seed=1)
    counts = first.forward(features, PAIR, T=500)
    np.testing.assert_array_equal(first.forward(features, PAIR, T=500), counts)
    assert not np.array_equal(convolution(1.0, seed=2).forward(features, PAIR, T=500), counts)
