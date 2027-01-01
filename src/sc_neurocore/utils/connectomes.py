# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Generates biologically plausible connectivity matrices

"""Draw small-world and scale-free connection matrices."""

from typing import Any
import numpy as np


class ConnectomeGenerator:
    """Generates biologically plausible connectivity matrices."""

    @staticmethod
    def generate_watts_strogatz(
        n_neurons: int, k_neighbors: int, p_rewire: float
    ) -> np.ndarray[Any, Any]:
        """Draw a small-world matrix after Watts and Strogatz.

        Every neuron is joined to its ``k_neighbors`` nearest ones on a ring. Then each forward
        connection moves to a random target with probability ``p_rewire``; the one back stays.

        Parameters
        ----------
        n_neurons : int
            Neurons, which is the number of rows and columns.
        k_neighbors : int
            Neighbours on the ring, half of them on each side. With as many as neurons or more,
            every neuron is joined to all others.
        p_rewire : float
            Probability that a forward connection moves.

        Returns
        -------
        np.ndarray[Any, Any]
            Matrix of 0 and 1, with the source in the row and the target in the column.
        """
        if k_neighbors >= n_neurons:
            return np.ones((n_neurons, n_neurons)) - np.eye(n_neurons)

        adj = np.zeros((n_neurons, n_neurons), dtype=int)

        # 1. Create Ring Lattice
        for i in range(n_neurons):
            for j in range(1, k_neighbors // 2 + 1):
                # Connect forward
                target = (i + j) % n_neurons
                adj[i, target] = 1
                adj[target, i] = 1  # Undirected for now, or directed?
                # Synapses are usually directed. Let's make it directed ring.

        # 2. Rewire
        for i in range(n_neurons):
            for j in range(1, k_neighbors // 2 + 1):
                target = (i + j) % n_neurons

                if np.random.random() < p_rewire:
                    # Delete old edge
                    adj[i, target] = 0

                    # Find new target (avoid self and existing)
                    new_target = i
                    while new_target == i or adj[i, new_target] == 1:
                        new_target = np.random.randint(0, n_neurons)

                    adj[i, new_target] = 1

        return adj

    @staticmethod
    def generate_scale_free(n_neurons: int) -> np.ndarray[Any, Any]:
        """Barabasi-Albert Scale-Free Model (Preferential Attachment)."""
        # Start with 2 connected nodes
        adj = np.zeros((n_neurons, n_neurons), dtype=int)
        adj[0, 1] = 1
        adj[1, 0] = 1
        degrees = np.zeros(n_neurons)
        degrees[0] = 1
        degrees[1] = 1

        active_nodes = 2

        for i in range(2, n_neurons):
            # Connect to m=1 or m=2 existing nodes based on degree
            # Prob(connect to j) = deg(j) / sum(deg)

            probs = degrees[:active_nodes] / np.sum(degrees[:active_nodes])

            # Select target
            target = np.random.choice(np.arange(active_nodes), p=probs)

            adj[i, target] = 1
            # Directed: i -> target

            degrees[i] += 1
            degrees[target] += 1
            active_nodes += 1

        return adj
