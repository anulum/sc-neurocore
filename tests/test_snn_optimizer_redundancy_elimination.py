# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestRedundancyElimination from former test_snn_optimizer.py

"""Focused suite: TestRedundancyElimination from former test_snn_optimizer.py."""

from __future__ import annotations

import warnings

import numpy as np
from sc_neurocore.snn_optimizer import (
    LayerNode,
    redundancy_elimination,
    SNNGraph,
)
from tests.snn_optimizer_support import (
    _make_graph,
)


class TestRedundancyElimination:
    """Merging neurons with identical weights."""

    def test_merges_identical(self) -> None:
        """Identical neurons are merged."""
        w = np.random.randn(1, 4)
        # 3 identical neurons
        weights = np.vstack([w, w, w + 0.001 * np.random.randn(1, 4)])
        g = SNNGraph(
            layers=[
                LayerNode("h", 4, 3, weights, firing_rates=np.full(3, 0.1)),
                LayerNode("out", 3, 1, np.random.randn(1, 3), firing_rates=np.full(1, 0.1)),
            ]
        )
        result = redundancy_elimination(g, correlation_threshold=0.99)
        assert result.neurons_removed >= 1

    def test_no_redundancy(self) -> None:
        """Distinct neurons are kept."""
        g = _make_graph()
        result = redundancy_elimination(g)
        assert result.neurons_removed == 0

    def test_a_neuron_merged_once_is_not_merged_again(self) -> None:
        """A neuron already merged into an earlier keeper is skipped by a later, similar one.

        Neuron 2 (at 7 degrees) correlates above 0.99 with neuron 0 (0 degrees) and with neuron 1
        (14 degrees), while neurons 0 and 1 do not correlate that well; it is merged once, into neuron 0.
        """
        angles = np.radians([0.0, 14.0, 7.0])
        weights = np.stack([np.cos(angles), np.sin(angles)], axis=1)
        graph = SNNGraph(layers=[LayerNode("hidden", 2, 3, weights.copy())])
        result = redundancy_elimination(graph, correlation_threshold=0.99)
        assert result.neurons_removed == 1
        np.testing.assert_allclose(graph.layers[0].weights[0], (weights[0] + weights[2]) / 2.0)
        np.testing.assert_allclose(graph.layers[0].weights[1], weights[1])

    def test_zero_weight_neurons_are_skipped_without_dividing(self) -> None:
        """Neurons whose weights are all zero have no direction: they are neither merged nor divided by."""
        weights = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0]])
        graph = SNNGraph(layers=[LayerNode("hidden", 2, 3, weights)])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = redundancy_elimination(graph)
        assert result.neurons_removed == 0
        assert graph.layers[0].n_neurons == 3
