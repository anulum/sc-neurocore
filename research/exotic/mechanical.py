# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Mechanical lattice network

"""Nodes joined by springs, whose equilibrium is the output and whose stiffness learns."""

import numpy as np
from dataclasses import dataclass


@dataclass
class MechanicalLatticeLayer:
    """Find the equilibrium of nodes that springs join.

    Parameters
    ----------
    n_nodes : int
        Number of nodes, each joined to every other one.
    learning_rate : float
        Growth of a stiffness for each unit of squared stretch.
    """

    n_nodes: int
    learning_rate: float = 0.01

    def __post_init__(self):
        """Draw each stiffness from 0.5 to 1.5 and start with all nodes at rest."""
        # Stiffness matrix (Symmetric)
        self.K = np.random.uniform(0.5, 1.5, (self.n_nodes, self.n_nodes))
        np.fill_diagonal(self.K, 0)  # No self-springs

        # Displacements
        self.x = np.zeros(self.n_nodes)

    def relax(self, inputs: np.ndarray, clamped_nodes: list):
        """Move the free nodes towards the balance of forces, in 50 sweeps.

        A node moves to ``(sum_j K[i, j] * x[j] + F[i]) / sum_j K[i, j]``, one after the other.

        Parameters
        ----------
        inputs : np.ndarray
            Outer force on each node.
        clamped_nodes : list
            Numbers of the nodes that do not move.
        """
        # Iterative relaxation (Gradient Descent on Energy)
        # Energy = 0.5 * Sum K_ij (x_i - x_j)^2 - Sum F_i x_i

        # Simple iterative update:
        # x_i_new = (Sum K_ij x_j + F_i) / Sum K_ij

        forces = inputs.copy()

        for _ in range(50):  # Relaxation steps
            for i in range(self.n_nodes):
                if i in clamped_nodes:
                    continue

                k_sum = np.sum(self.K[i])
                if k_sum == 0:
                    continue

                # Weighted avg of neighbors
                neighbor_force = np.dot(self.K[i], self.x)
                self.x[i] = (neighbor_force + forces[i]) / k_sum

    def train(self):
        """Stiffen each spring by its squared stretch and keep it from 0.1 to 2."""
        # Calculate strain (x_i - x_j)^2
        # Use simple rule: K += alpha * (x_i - x_j)^2
        # (This is like Hebbian: correlated movement reinforces connection)

        x_diff = self.x[:, None] - self.x[None, :]
        strain = x_diff**2

        self.K += self.learning_rate * strain
        self.K = np.clip(self.K, 0.1, 2.0)
        np.fill_diagonal(self.K, 0)
