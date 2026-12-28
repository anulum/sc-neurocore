# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Spin network

"""A graph of spins that grows by one kind of move, after loop quantum gravity."""

import numpy as np
from dataclasses import dataclass, field
from typing import List


@dataclass
class SpinNode:
    """Hold a node of the graph.

    Parameters
    ----------
    id : int
        Position of the node in the network.
    spin : float
        Spin number ``j``, a multiple of one half.
    links : list of int
        Numbers of the nodes to which it leads.
    """

    id: int
    spin: float = 0.5  # j value (volume quantum)
    links: List[int] = field(default_factory=list)


@dataclass
class SpinNetwork:
    """Start as a ring of nodes with spin one half.

    Parameters
    ----------
    n_nodes : int
        Number of nodes at the start.
    """

    n_nodes: int

    def __post_init__(self):
        """Link each node to the next one and the last to the first."""
        # Create a simple connected graph
        self.nodes = [
            SpinNode(i, spin=0.5, links=[(i + 1) % self.n_nodes]) for i in range(self.n_nodes)
        ]

    def pachner_move_1_3(self, node_idx: int):
        """Add two nodes that form a loop with an existing one.

        The move is reduced: the links that the node already has stay with it.

        Parameters
        ----------
        node_idx : int
            Number of the existing node.
        """
        # Create 2 new nodes
        n1_id = len(self.nodes)
        n2_id = len(self.nodes) + 1

        # New nodes with spin
        self.nodes.append(SpinNode(n1_id, spin=0.5))
        self.nodes.append(SpinNode(n2_id, spin=0.5))

        # Rewire (Simplified topology change)
        # Connect target node to new nodes
        self.nodes[node_idx].links.append(n1_id)
        self.nodes[n1_id].links.append(n2_id)
        self.nodes[n2_id].links.append(node_idx)

    def calculate_volume(self) -> float:
        """Add up the contributions of all nodes.

        Returns
        -------
        float
            Sum of ``sqrt(j * (j + 1))``, without a unit.
        """
        total_vol = 0.0
        for node in self.nodes:
            j = node.spin
            total_vol += np.sqrt(j * (j + 1))
        return total_vol
