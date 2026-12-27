# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Spike-native graph neural networks

"""Graph networks whose messages are spikes, for the forward pass in NumPy.

In every step a node sends spikes for its features, takes the mean of the spikes of its
neighbours, and weights them into leaky neurons that fire. Compare Zhu et al., Spiking graph
convolutional networks, IJCAI 2022: there the features are averaged first and the mean is
turned into spikes, and one network averages several times before one layer of neurons.

The weights are random, and there is no training here.
"""

from __future__ import annotations

from typing import Any

from dataclasses import dataclass

import numpy as np


class SpikeGraphConv:
    """One round of messages between neighbours.

    Parameters
    ----------
    in_features : int
        Number of features of a node.
    out_features : int
        Number of neurons for each node.
    threshold : float, default=1.0
        Potential at which a neuron fires; it loses this much with a spike.
    tau_mem : float, default=10.0
        Time constant of the leak in steps; the potential keeps `exp(-1 / tau_mem)`.
    seed : int, default=42
        Seed of the random weights and of the spikes that the nodes send.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        threshold: float = 1.0,
        tau_mem: float = 10.0,
        seed: int = 42,
    ):
        self.in_features = in_features
        self.out_features = out_features
        self.threshold = threshold
        self.tau_mem = tau_mem
        self.seed = seed

        rng = np.random.RandomState(seed)
        self.W = rng.randn(out_features, in_features) * np.sqrt(2.0 / in_features)

    def forward(
        self,
        node_features: np.ndarray[Any, Any],
        adjacency: np.ndarray[Any, Any],
        T: int = 8,
    ) -> np.ndarray[Any, Any]:
        """Send spikes for `T` steps and count what the neurons fire.

        Parameters
        ----------
        node_features : np.ndarray[Any, Any]
            One row for each node: the probability of a spike in a step, 0 to 1. A value above 1
            counts as 1, a negative one as 0.
        adjacency : np.ndarray[Any, Any]
            Square matrix, 1 in row `i` and column `j` where node `i` hears node `j`.
        T : int, default=8
            Number of steps.

        Returns
        -------
        np.ndarray[Any, Any]
            Spike counts, one row for each node and one column for each neuron. The same call
            gives the same counts again, because the spikes are drawn from `seed`.
        """
        rng = np.random.default_rng(self.seed)
        heard = np.clip(adjacency.sum(axis=1, keepdims=True), 1, None)
        leak = np.exp(-1.0 / self.tau_mem)

        potential = np.zeros((node_features.shape[0], self.out_features))
        spike_counts = np.zeros_like(potential)
        for _ in range(T):
            sent = (rng.random(node_features.shape) < node_features).astype(np.float64)
            message = adjacency @ sent / heard
            potential = leak * potential + message @ self.W.T
            spikes = (potential >= self.threshold).astype(np.float64)
            potential -= spikes * self.threshold
            spike_counts += spikes
        return spike_counts


@dataclass
class SpikeGNNLayer:
    """Several rounds of messages, with a readout for the whole graph.

    Parameters
    ----------
    layer_dims : list[int]
        Numbers of features: of the input, of every round between, of the output.
    threshold : float, default=1.0
        Threshold of the neurons in every round.
    T : int, default=8
        Number of steps in every round.

    Attributes
    ----------
    layer_dims : list[int]
        Numbers of features: of the input, of every round between, of the output.
    threshold : float, default=1.0
        Threshold of the neurons in every round.
    T : int, default=8
        Number of steps in every round.
    """

    layer_dims: list[int]
    threshold: float = 1.0
    T: int = 8

    def __post_init__(self) -> None:
        """Build the per-layer spiking graph-convolution stack."""
        self.convs = []
        for i in range(len(self.layer_dims) - 1):
            self.convs.append(
                SpikeGraphConv(
                    self.layer_dims[i],
                    self.layer_dims[i + 1],
                    threshold=self.threshold,
                    seed=42 + i,
                )
            )

    def forward(
        self, node_features: np.ndarray[Any, Any], adjacency: np.ndarray[Any, Any]
    ) -> np.ndarray[Any, Any]:
        """Run all rounds.

        Parameters
        ----------
        node_features : np.ndarray[Any, Any]
            One row for each node, values from 0 to 1.
        adjacency : np.ndarray[Any, Any]
            Square matrix, 1 in row `i` and column `j` where node `i` hears node `j`.

        Returns
        -------
        np.ndarray[Any, Any]
            Spike counts of the last round, divided by the largest one, one row for each node.
            The counts of every round are divided so before the next round takes them.
        """
        h = node_features
        for conv in self.convs:
            h = conv.forward(h, adjacency, T=self.T)
            max_val = h.max()
            if max_val > 0:
                h = h / max_val
        return h

    def graph_classify(
        self, node_features: np.ndarray[Any, Any], adjacency: np.ndarray[Any, Any]
    ) -> int:
        """Return the number of the output with the largest sum over all nodes.

        Parameters
        ----------
        node_features : np.ndarray[Any, Any]
            One row for each node, values from 0 to 1.
        adjacency : np.ndarray[Any, Any]
            Square matrix, 1 in row `i` and column `j` where node `i` hears node `j`.

        Returns
        -------
        int
            Number of the output; the first one where several are equal.
        """
        node_out = self.forward(node_features, adjacency)
        graph_vec = node_out.sum(axis=0)
        return int(np.argmax(graph_vec))

    @property
    def n_layers(self) -> int:
        """Return the number of graph-convolution layers."""
        return len(self.convs)
