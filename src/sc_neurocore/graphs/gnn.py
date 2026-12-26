# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Graph convolution layer

"""Graph convolution over an adjacency matrix with degree normalisation."""

from __future__ import annotations

from typing import Any

import numpy as np


class StochasticGraphLayer:
    """Average the features of the neighbours, weight them and apply ``tanh``.

    The layer computes ``tanh(D^-1 A X W)`` with floating-point numbers. The class of the
    same name in ``sc_neurocore_engine`` gives the same values from its ``forward`` and
    passes the messages as bitstreams in its ``forward_sc``.

    Parameters
    ----------
    adj_matrix : np.ndarray[Any, Any]
        Edge weights of shape ``(nodes, nodes)``. Row ``i`` holds the edges into node ``i``.
    n_features : int
        Features of each node. The square weight matrix is drawn from the global
        generator of NumPy, uniform in [0, 1).
    """

    def __init__(self, adj_matrix: np.ndarray[Any, Any], n_features: int):
        self.adj = adj_matrix
        self.n_nodes = adj_matrix.shape[0]
        self.n_features = n_features
        self.weights = np.random.uniform(0, 1, (n_features, n_features))

    def forward(self, node_features: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Compute the new features of every node.

        Parameters
        ----------
        node_features : np.ndarray[Any, Any]
            Features of shape ``(nodes, n_features)``, as numbers of any type.

        Returns
        -------
        np.ndarray[Any, Any]
            Values between -1 and 1 of the same shape. A node without edges gives zeros.

        Raises
        ------
        ValueError
            If the features have another shape.
        """
        # Sums of small whole numbers would wrap, and those of truth values would stay one.
        adjacency = np.asarray(self.adj, dtype=np.float64)
        features = np.asarray(node_features, dtype=np.float64)
        if features.shape != (self.n_nodes, self.n_features):
            raise ValueError(
                f"node_features must have shape ({self.n_nodes}, {self.n_features}), "
                f"got {features.shape}"
            )
        degrees = np.sum(adjacency, axis=1, keepdims=True)
        neighbours = np.dot(adjacency, features) / np.where(degrees == 0, 1, degrees)
        activated: np.ndarray[Any, Any] = np.tanh(np.dot(neighbours, self.weights))
        return activated
