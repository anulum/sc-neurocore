# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestSpikeGNNLayer from former test_spike_gnn.py

"""Test several rounds of spike messages and the readout for a whole graph."""

from __future__ import annotations

import numpy as np

from sc_neurocore.spike_gnn import SpikeGNNLayer


def chain(nodes: int) -> np.ndarray[tuple[int, int], np.dtype[np.float64]]:
    """Give a graph in which every node hears the ones beside it."""
    graph = np.zeros((nodes, nodes))
    for node in range(nodes - 1):
        graph[node, node + 1] = graph[node + 1, node] = 1.0
    return graph


def test_a_signal_moves_one_node_in_each_round() -> None:
    """After three rounds a signal of the first node has reached the fourth and no further."""
    network = SpikeGNNLayer([1, 1, 1, 1], T=50)
    for conv in network.convs:
        conv.W[:] = 1.0
    signal = np.zeros((6, 1))
    signal[0] = 1.0
    output = network.forward(signal, chain(6))[:, 0]
    assert network.n_layers == 3
    np.testing.assert_array_equal(output > 0, [False, True, False, True, False, False])


def test_the_counts_of_the_last_round_are_divided_by_the_largest() -> None:
    """The default network answers, and its largest output is 1."""
    features = np.random.default_rng(6).random((12, 8))
    output = SpikeGNNLayer([8, 16, 4]).forward(features, chain(12))
    assert output.shape == (12, 4)
    assert output.min() >= 0.0
    assert output.max() == 1.0


def test_a_graph_without_a_signal_stays_silent() -> None:
    """Without a spike the counts stay zero and nothing is divided by zero."""
    output = SpikeGNNLayer([2, 3, 2]).forward(np.zeros((4, 2)), chain(4))
    np.testing.assert_array_equal(output, np.zeros((4, 2)))


def test_the_readout_names_the_output_with_the_largest_sum() -> None:
    """The weights decide the class: a feature drives the output that it is tied to."""
    network = SpikeGNNLayer([3, 3], T=20)
    network.convs[0].W[:] = np.eye(3)
    for wanted in range(3):
        features = np.zeros((5, 3))
        features[:, wanted] = 1.0
        assert network.graph_classify(features, chain(5)) == wanted
