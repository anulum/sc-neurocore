# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Bridge utilities for converting weights between DL

"""Bridge utilities for converting weights between DL frameworks and SC-NeuroCore."""

from __future__ import annotations

import logging
from typing import Any, Dict

import numpy as np

logger = logging.getLogger(__name__)


def normalize_weights(weights: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """Scale weights linearly to [0, 1] for unipolar streams; equal weights become 0.5."""
    w_min = weights.min()
    w_max = weights.max()
    if w_max == w_min:
        uniform: np.ndarray[Any, Any] = np.ones_like(weights) * 0.5
        return uniform
    normalised: np.ndarray[Any, Any] = (weights - w_min) / (w_max - w_min)
    return normalised


def layer_weights(layer: Any) -> Any:
    """Give the weights that a layer computes with.

    Parameters
    ----------
    layer : Any
        Any layer.

    Returns
    -------
    Any
        Matrix with one row per neuron: the sparse matrix of a layer with sparse
        connections, an array for other layers, and ``None`` for a layer without weights.
    """
    if hasattr(layer, "weights_csr"):
        return layer.weights_csr
    if hasattr(layer, "get_weights"):
        return layer.get_weights()
    return getattr(layer, "weights", None)


def store_layer_weights(layer: Any, weights: Any) -> None:
    """Write weights into a layer and into the copies that the layer computes with.

    Assigning ``layer.weights`` alone is not enough: a vectorised layer multiplies packed
    bits made from its weights, and a learning layer the weights of its synapses.

    Parameters
    ----------
    layer : Any
        Layer for which :func:`layer_weights` gives a matrix.
    weights : Any
        Array of the same shape, one row per neuron. A layer with sparse connections takes
        a sparse matrix too, and has afterwards the connections of the matrix.

    Raises
    ------
    ValueError
        If the layer has no weights, or weights of another shape.
    """
    present = layer_weights(layer)
    if present is None or present.shape != weights.shape:
        raise ValueError(
            f"weights of shape {weights.shape} do not fit a layer with "
            f"{'none' if present is None else f'weights of shape {present.shape}'}"
        )
    if hasattr(layer, "weights_csr"):
        layer.weights_csr = type(present)(weights)
        layer.mask_csr = layer.weights_csr.copy()
        layer.mask_csr.data = np.ones(layer.weights_csr.nnz, dtype=np.float32)
        layer._pack_sparse_weights()
        return
    if hasattr(layer, "synapses"):
        for synapses, row in zip(layer.synapses, weights, strict=True):
            for synapse, weight in zip(synapses, row, strict=True):
                synapse.update_weight(float(weight))
    if hasattr(layer, "weights"):
        layer.weights = weights
    if hasattr(layer, "_refresh_packed_weights"):
        layer._refresh_packed_weights()


class SCBridge:
    """Bridge between standard DL frameworks (like PyTorch) and SC-NeuroCore."""

    @staticmethod
    def load_from_state_dict(state_dict: Dict[str, Any], layer_mapping: Dict[str, Any]) -> None:
        """
        Load weights from a state_dict (numpy or torch tensors) into SC layers.

        Args:
            state_dict: Dictionary mapping "layer_name.weight" to arrays.
            layer_mapping: Dictionary mapping "layer_name" to SCLayer instances.
        """
        logger.info("SCBridge: Loading model weights...")

        for name, layer in layer_mapping.items():
            # Look for weight key
            weight_key = f"{name}.weight"

            if weight_key in state_dict:
                w = np.array(state_dict[weight_key])
                logger.info("  Found weights for %s: shape %s", name, w.shape)

                # Normalize for SC
                w_norm = normalize_weights(w)

                # Scaled weights would connect all neurons of a layer with sparse connections.
                present = None if hasattr(layer, "weights_csr") else layer_weights(layer)
                if present is None:
                    logger.warning("  Layer %s does not have 'weights' attribute.", name)
                elif present.shape == w_norm.shape:
                    store_layer_weights(layer, w_norm)
                else:
                    logger.warning(
                        "  Shape mismatch for %s. SC: %s, Dict: %s", name, present.shape, w.shape
                    )
            else:
                logger.debug("  No weights found for %s", name)

    @staticmethod
    def export_to_numpy(layers: Dict[str, Any]) -> Dict[str, np.ndarray[Any, Any]]:
        """Export the weights of the layers as a dictionary of NumPy arrays."""
        state = {}
        for name, layer in layers.items():
            weights = layer_weights(layer)
            if weights is not None:
                dense = weights.toarray() if hasattr(weights, "toarray") else weights
                state[f"{name}.weight"] = dense
        return state
