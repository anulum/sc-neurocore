# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Recursive self-improvement model

"""A rule that raises the weights of a layer where they change most from cell to cell."""

import numpy as np
from dataclasses import dataclass


@dataclass
class RecursiveSelfImprover:
    """Raise the weights of a layer by one per cent of their local slope."""

    def improve(self, layer):
        """Raise the weights of a layer in place.

        Parameters
        ----------
        layer : object
            A layer with a two-dimensional array ``weights``. Its packed copy is renewed if it has
            one.

        Returns
        -------
        float or None
            Mean rise before the weights are kept from 0 to 1, or None for a layer without weights.
        """
        if not hasattr(layer, "weights"):
            return

        weights = layer.weights
        # Meta-analysis: Find high-variance regions (high information)
        # np.gradient on 2D returns [grad_y, grad_x]. We sum magnitudes.
        grads = np.gradient(weights)
        analysis = np.sqrt(sum(g**2 for g in grads))

        # Improvement step: recursive reinforcement
        # W_new = W + alpha * Analysis(W)
        improvement = 0.01 * analysis
        layer.weights += improvement
        layer.weights = np.clip(layer.weights, 0, 1)

        if hasattr(layer, "_refresh_packed_weights"):
            layer._refresh_packed_weights()

        return np.mean(improvement)
