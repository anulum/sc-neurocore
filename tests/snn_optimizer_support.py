# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Networks for the tests of the optimiser and their output

"""A three-layer network and a run that shows what a network puts out."""

from __future__ import annotations

from typing import Any

import numpy as np

from sc_neurocore import StochasticLIFNeuron
from sc_neurocore.snn_optimizer import LayerNode, SNNGraph


def three_layers(seed: int = 1) -> SNNGraph:
    """Build a network of 10, 8, 4 and 2 units with random weights, in which every neuron fires."""
    rng = np.random.default_rng(seed)
    return SNNGraph(
        layers=[
            LayerNode("h1", 10, 8, rng.standard_normal((8, 10)), firing_rates=np.full(8, 0.15)),
            LayerNode("h2", 8, 4, rng.standard_normal((4, 8)), firing_rates=np.full(4, 0.1)),
            LayerNode("out", 4, 2, rng.standard_normal((2, 4)), firing_rates=np.full(2, 0.2)),
        ]
    )


def run(graph: SNNGraph, steps: int = 200, seed: int = 3) -> list[np.ndarray[Any, Any]]:
    """Return the spikes of every layer, one row for each step, for random input spikes.

    Each neuron is a leaky integrate-and-fire neuron without noise, which receives the weighted sum
    of the spikes before it. A linear layer hands its weighted sum on and is given as it is.
    """
    inputs = np.random.default_rng(seed).random((steps, graph.layers[0].n_inputs)) < 0.3
    signal = inputs.astype(float)
    layers = []
    for layer in graph.layers:
        current = signal @ layer.weights.T
        if layer.neuron_type != "linear":
            neurons = [StochasticLIFNeuron(resistance=1.0) for _ in range(layer.n_neurons)]
            current = np.array(
                [[cell.step(float(x)) for cell, x in zip(neurons, row)] for row in current],
                dtype=float,
            ).reshape(steps, layer.n_neurons)
        layers.append(current)
        signal = current
    return layers
