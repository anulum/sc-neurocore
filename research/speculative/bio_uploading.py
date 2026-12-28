# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Connectome emulator

"""A random network of stochastic neurons, after the emulation of a connectome."""

import numpy as np
from dataclasses import dataclass
from sc_neurocore.neurons.stochastic_lif import StochasticLIFNeuron


@dataclass
class ConnectomeEmulator:
    """Run neurons that hear the last spikes of each other.

    The connections are kept as a full matrix, so the size is limited by memory.

    Parameters
    ----------
    n_neurons : int
        Number of neurons.
    sparsity : float
        Share of the connections that exist, which is also their largest weight.
    """

    n_neurons: int
    sparsity: float = 0.01

    def __post_init__(self):
        """Draw the connections and make the neurons."""
        # Sparse Adjacency Matrix (Weights)
        # Using a dense mock for small scale, real use would use scipy.sparse
        self.adj = np.random.random((self.n_neurons, self.n_neurons))
        self.adj[self.adj > self.sparsity] = 0

        self.neurons = [StochasticLIFNeuron() for _ in range(self.n_neurons)]
        self.spikes = np.zeros(self.n_neurons, dtype=np.uint8)

    def step(self) -> np.ndarray:
        """Give each neuron the weighted spikes of the last step.

        Returns
        -------
        np.ndarray
            One for each neuron that spikes now, else zero.
        """
        # 1. Compute incoming currents
        # I = Adj * Spikes_prev
        currents = np.dot(self.adj, self.spikes)

        # 2. Update all neurons
        new_spikes = np.zeros(self.n_neurons, dtype=np.uint8)
        for i in range(self.n_neurons):
            new_spikes[i] = self.neurons[i].step(currents[i])

        self.spikes = new_spikes
        return self.spikes
