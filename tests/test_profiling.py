# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Memory estimate against the arrays that the layers hold

"""Compare the memory estimate with the arrays that the layers of the package hold."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sc_neurocore import (
    SCConv2DLayer,
    SCDenseLayer,
    SCLearningLayer,
    SCRecurrentLayer,
    VectorizedSCLayer,
    estimate_memory,
)
from sc_neurocore.layers import LateralInhibition, PredictiveCodingSCLayer


@pytest.mark.parametrize("length", [64, 100, 256])
def test_a_packed_layer_is_counted_as_it_lies_in_memory(length: int) -> None:
    """Weights and packed bitstreams have the bytes of the layer's own arrays."""
    layer = VectorizedSCLayer(50, 12, length=length, use_gpu=False, seed=1)
    result = estimate_memory([layer], unit="B")
    assert layer.packed_weights is not None
    assert result["weights_bytes"] == layer.weights.nbytes
    assert result["packed_bytes"] == layer.packed_weights.nbytes
    assert result["neuron_state_bytes"] == 12 * 9
    total = layer.weights.nbytes + layer.packed_weights.nbytes + 12 * 9
    assert result["total_bytes"] == total
    assert result["total_human"] == f"{total}.00 B"


def test_a_sparse_layer_counts_its_connections() -> None:
    """Only the connections take space, each with its index."""
    pytest.importorskip("scipy")
    layer = VectorizedSCLayer(200, 20, length=128, sparse=True, connectivity=0.1, seed=2)
    matrix = layer.weights_csr
    result = estimate_memory([layer])
    held = matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes
    assert result["weights_bytes"] == held
    assert result["packed_bytes"] == matrix.nnz * 2 * 8
    assert matrix.nnz < 200 * 20
    assert result["neuron_state_bytes"] == 20 * 9


def test_the_other_layers_are_counted_too() -> None:
    """Shared weights, synapses, kernels and both paths of a reservoir are weights."""
    dense = SCDenseLayer(3, [0.5, 0.3], [0.8, 0.6], x_min=0.0, x_max=1.0, w_min=0.0, w_max=1.0)
    counts: list[tuple[Any, int]] = [
        (dense, 2),
        (SCLearningLayer(4, 3), 12),
        (PredictiveCodingSCLayer(4, 3), 12),
        (SCRecurrentLayer(4, 3, seed=1), 12 + 9),
    ]
    for layer, weights in counts:
        result = estimate_memory([layer])
        words = int(np.ceil(layer.length / 64))
        assert result["weights_bytes"] == weights * 8, type(layer).__name__
        assert result["packed_bytes"] == weights * words * 8, type(layer).__name__
        assert result["neuron_state_bytes"] == 3 * 9, type(layer).__name__
    convolution = estimate_memory([SCConv2DLayer(2, 5, 3, length=64)])
    assert convolution["weights_bytes"] == convolution["packed_bytes"] == 2 * 5 * 3 * 3 * 8
    assert convolution["neuron_state_bytes"] == 0


def test_layers_add_up_and_one_without_weights_counts_nothing() -> None:
    """The estimate of a list is the sum over its layers."""
    first, second = (VectorizedSCLayer(n, 5, length=64, seed=3) for n in (10, 20))
    alone = [estimate_memory([layer])["total_bytes"] for layer in (first, second)]
    together = estimate_memory([first, LateralInhibition(5), second])
    assert together["total_bytes"] == sum(alone)
    assert estimate_memory([])["total_bytes"] == 0


def test_units_are_powers_of_1024() -> None:
    """The same bytes are read in every unit, and another unit is refused."""
    layer = SCConv2DLayer(8, 16, 7, length=2048)
    total = estimate_memory([layer])["total_bytes"]
    for power, unit in enumerate(("B", "KB", "MB", "GB")):
        value, name = estimate_memory([layer], unit=unit)["total_human"].split()
        assert name == unit
        assert float(value) == pytest.approx(total / 1024**power, abs=0.005)
    with pytest.raises(ValueError, match="unit must be one of B, KB, MB, GB, not 'TB'"):
        estimate_memory([layer], unit="TB")
