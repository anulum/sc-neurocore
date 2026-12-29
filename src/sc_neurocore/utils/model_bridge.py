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


def normalize_weights(
    weights: np.ndarray[Any, Any], *, encoding: str = "unipolar"
) -> np.ndarray[Any, Any]:
    """Scale a weight matrix for unipolar or bipolar bitstreams.

    Parameters
    ----------
    weights : np.ndarray[Any, Any]
        Nonempty array of Boolean, integer or finite real floating point values.
    encoding : str, default="unipolar"
        The bitstream encoding of the receiving layer, ``"unipolar"`` or ``"bipolar"``.

    Returns
    -------
    np.ndarray[Any, Any]
        Values of the original shape. For unipolar streams the minimum maps to zero
        and the maximum to one. A constant maps to one half. For bipolar streams
        each weight is divided by the largest magnitude, preserving the signs
        and leaving an all-zero matrix at zero.

    Raises
    ------
    TypeError
        If the array has a nonnumeric or complex data type.
    ValueError
        If the encoding is unknown, or the array is empty or contains an infinity
        or a NaN.
    """
    if weights.dtype.kind not in "biuf":
        raise TypeError("weights must be real numbers or Booleans")
    if weights.size == 0:
        raise ValueError("cannot scale an empty weight array")
    w_min = weights.min()
    w_max = weights.max()
    if not np.isfinite(w_min) or not np.isfinite(w_max):
        raise ValueError("weights must be finite")
    if encoding == "bipolar":
        # Take the absolute value after conversion. The magnitude of the smallest
        # signed integer is one greater than the largest positive integer.
        magnitude = max(abs(w_min.item()), abs(w_max.item()))
        dtype = weights.dtype.type if weights.dtype.kind == "f" else np.float64
        signed: np.ndarray[Any, Any] = np.divide(weights, magnitude or 1, dtype=dtype)
        return signed
    if encoding != "unipolar":
        raise ValueError("encoding must be 'unipolar' or 'bipolar'")
    if w_max == w_min:
        uniform: np.ndarray[Any, Any] = np.ones_like(weights) * 0.5
        return uniform
    if weights.dtype.kind in "biu":
        # Each distance fits in uint64, even across zero. Subtract modulo 2**64
        # before converting to float so that adjacent large integers stay distinct.
        offsets = weights.astype(np.uint64)
        offsets -= np.asarray(w_min).astype(np.uint64)
        probabilities: np.ndarray[Any, Any] = offsets / float(int(w_max) - int(w_min))
        return probabilities
    if w_min < 0 < w_max and max(-w_min, w_max) > np.finfo(weights.dtype).max / 2:
        # Halving both sides preserves the ratios and keeps the span finite.
        weights = weights * 0.5
        w_min = weights.min()
        w_max = weights.max()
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
        """Load the matching dense matrices from a checkpoint.

        Parameters
        ----------
        state_dict : Dict[str, Any]
            NumPy arrays or CPU tensors under keys of the form ``name.weight``.
        layer_mapping : Dict[str, Any]
            Layer instances keyed by name. Each matrix uses its layer's
            ``sc_mode``, defaulting to unipolar if the layer has no such attribute.
            Missing entries, sparse layers, layers without weights and matrices
            of a different shape are skipped.

        Raises
        ------
        TypeError
            If a matching matrix has a nonnumeric or complex data type.
        ValueError
            If a matching layer has an unknown encoding, or its matrix is empty
            or contains an infinity or a NaN. All matching matrices are scaled
            before the first layer is updated.
        """
        logger.info("SCBridge: Loading model weights...")
        pending: list[tuple[Any, np.ndarray[Any, Any]]] = []
        for name, layer in layer_mapping.items():
            # Look for weight key
            weight_key = f"{name}.weight"

            if weight_key in state_dict:
                w = np.asarray(state_dict[weight_key])
                logger.info("  Found weights for %s: shape %s", name, w.shape)

                # Scaled weights would connect all neurons of a layer with sparse connections.
                present = None if hasattr(layer, "weights_csr") else layer_weights(layer)
                if present is None:
                    logger.warning("  Layer %s does not have 'weights' attribute.", name)
                elif present.shape == w.shape:
                    encoding = getattr(layer, "sc_mode", "unipolar")
                    try:
                        scaled = normalize_weights(w, encoding=encoding)
                    except TypeError as exc:
                        raise TypeError(f"Cannot load {weight_key}: {exc}") from exc
                    except ValueError as exc:
                        raise ValueError(f"Cannot load {weight_key}: {exc}") from exc
                    pending.append((layer, scaled))
                else:
                    logger.warning(
                        "  Shape mismatch for %s. SC: %s, Dict: %s", name, present.shape, w.shape
                    )
            else:
                logger.debug("  No weights found for %s", name)

        for layer, scaled_weights in pending:
            store_layer_weights(layer, scaled_weights)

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
