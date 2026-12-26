# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Memory and result of packing the weight streams

"""Packing works block by block and gives what one large draw gives."""

from __future__ import annotations

import tracemalloc

import numpy as np
from numpy.typing import NDArray
import pytest

from sc_neurocore.layers.memristive import MemristiveDenseLayer
from sc_neurocore.layers.vectorized_layer import VectorizedSCLayer

NEURONS, INPUTS, LENGTH = 41, 60, 1000


def _packed(bits: NDArray[np.bool_]) -> NDArray[np.uint64]:
    """Pack whole streams with NumPy, the first bit lowest."""
    padding = [(0, 0)] * (bits.ndim - 1) + [(0, -bits.shape[-1] % 64)]
    return np.packbits(np.pad(bits, padding), axis=-1, bitorder="little").view("<u8")


@pytest.mark.parametrize(("encoding", "low"), [("unipolar", 0.0), ("bipolar", -1.0)])
@pytest.mark.parametrize(
    ("neurons", "inputs", "length"),
    [(1, 1, 1), (3, 4, 64), (NEURONS, INPUTS, LENGTH), (4, 256, 4096), (3, 20, 65_537)],
    ids=["one bit", "part of a block", "last block not full", "whole blocks", "row above a block"],
)
def test_a_seeded_layer_packs_the_numbers_of_one_draw(
    encoding: str, low: float, neurons: int, inputs: int, length: int
) -> None:
    """The number of blocks, from a part of one to one for each row, changes no bit."""
    weights = np.random.default_rng(1).uniform(low, 1.0, (neurons, inputs))
    layer = VectorizedSCLayer.from_exported_weights(
        {"weight": weights, "encoding": encoding}, length=length, use_gpu=False, seed=7
    )
    draws = np.random.default_rng(7).random((neurons, inputs, length))
    probabilities = (weights - low) / (1.0 - low)
    np.testing.assert_array_equal(layer.packed_weights, _packed(draws < probabilities[..., None]))


def test_a_layer_without_a_seed_follows_the_global_generator() -> None:
    """The weights come first, then all streams in order, and nothing more is drawn."""
    np.random.seed(3)
    layer = VectorizedSCLayer(n_inputs=INPUTS, n_neurons=NEURONS, length=LENGTH, use_gpu=False)
    following = np.random.random()

    np.random.seed(3)
    weights = np.random.uniform(0.0, 1.0, (NEURONS, INPUTS))
    draws = np.random.random((NEURONS, INPUTS, LENGTH))
    np.testing.assert_array_equal(layer.packed_weights, _packed(draws < weights[..., None]))
    assert np.random.random() == following


def test_the_memory_does_not_grow_with_the_layer() -> None:
    """One draw for all 20 million bits takes 164 MB; the packed streams take 2.6 MB."""
    tracemalloc.start()
    try:
        layer = VectorizedSCLayer(n_inputs=100, n_neurons=100, length=2048, use_gpu=False)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert layer.packed_weights is not None
    assert layer.packed_weights.nbytes == 2_560_000
    assert peak < 32_000_000


def test_a_row_longer_than_a_block_needs_no_more_memory() -> None:
    """One neuron with 4,096 inputs holds a part of its row at a time, not all 34 MB."""
    tracemalloc.start()
    try:
        VectorizedSCLayer(n_inputs=4096, n_neurons=1, length=1024, use_gpu=False)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 25_000_000


@pytest.mark.parametrize("shape", [(3,), (1, 2, 3)])
def test_weights_that_are_no_matrix_are_refused(shape: tuple[int, ...]) -> None:
    """A vector is not spread over the neurons when the defects are drawn again."""
    layer = MemristiveDenseLayer(n_inputs=3, n_neurons=2, length=64, use_gpu=False)
    layer.weights = np.ones(shape)
    with pytest.raises(ValueError, match="weights must be a matrix, got shape"):
        layer.apply_hardware_defects()
