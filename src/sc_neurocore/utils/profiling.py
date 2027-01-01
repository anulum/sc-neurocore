# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Memory estimation for SC-NeuroCore networks

"""Memory estimation for SC-NeuroCore networks."""

from __future__ import annotations

from typing import Any

import numpy as np

from .model_bridge import layer_weights

_UNITS = {"B": 1, "KB": 1024, "MB": 1024**2, "GB": 1024**3}


def _weight_arrays(layer: Any) -> list[Any]:
    """Return the weight matrices of a layer, those of an input and a feedback path apart."""
    weights = layer_weights(layer)
    if weights is not None:
        return [weights]
    names = ("weight_values", "kernels", "W_in", "W_rec")
    return [np.asarray(getattr(layer, name)) for name in names if hasattr(layer, name)]


def estimate_memory(layers: list[Any], unit: str = "MB") -> dict[str, Any]:
    """Estimate memory usage of a list of SC layers.

    Example::

        from sc_neurocore import VectorizedSCLayer
        from sc_neurocore.utils.profiling import estimate_memory

        layers = [
            VectorizedSCLayer(n_inputs=50, n_neurons=128, length=256),
            VectorizedSCLayer(n_inputs=128, n_neurons=10, length=256),
        ]
        print(estimate_memory(layers, unit="KB"))
        # {'weights_bytes': 61440, 'packed_bytes': 245760, 'neuron_state_bytes': 1242,
        #  'total_bytes': 308442, 'total_human': '301.21 KB'}

    Parameters
    ----------
    layers : list[Any]
        Layers of the package; one without weights, such as an inhibition, counts nothing.
    unit : str, default="MB"
        "B", "KB", "MB" or "GB", each 1024 times the one before.

    Returns
    -------
    dict[str, Any]
        ``weights_bytes`` of the matrices, of a sparse one with its indices; ``packed_bytes``
        for a bitstream of the layer's ``length`` at each connection, in words of 64 bits;
        ``neuron_state_bytes`` for a voltage and a spike flag of each neuron, nothing for a
        convolution, whose output has the size of its image; and their sum as ``total_bytes``
        and as text in ``total_human``.

    Raises
    ------
    ValueError
        If the unit is another one.
    """
    if unit not in _UNITS:
        raise ValueError(f"unit must be one of {', '.join(_UNITS)}, not {unit!r}")
    weights_bytes = 0
    packed_bytes = 0
    neuron_state_bytes = 0
    for layer in layers:
        arrays = _weight_arrays(layer)
        words = -(-getattr(layer, "length", 256) // 64)
        for array in arrays:
            sparse = hasattr(array, "indptr")
            parts = (array.data, array.indices, array.indptr) if sparse else (array,)
            weights_bytes += sum(part.nbytes for part in parts)
            packed_bytes += (array.nnz if sparse else array.size) * words * 8
        if arrays and not hasattr(layer, "kernels"):
            neuron_state_bytes += layer.n_neurons * 9  # 8 bytes float + 1 byte flag
    total = weights_bytes + packed_bytes + neuron_state_bytes
    return {
        "weights_bytes": weights_bytes,
        "packed_bytes": packed_bytes,
        "neuron_state_bytes": neuron_state_bytes,
        "total_bytes": total,
        "total_human": f"{total / _UNITS[unit]:.2f} {unit}",
    }
