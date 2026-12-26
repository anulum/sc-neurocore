# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for JIT kernel contracts

"""Contracts for low-level bit-packing JIT kernels."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.accel.jit_kernels import jit_pack_bits, jit_vec_mac


def test_jit_pack_bits_encodes_zero_and_full_words() -> None:
    """A word of zeros is packed as zero and a word of ones as all bits set."""
    packed_zero = np.zeros(1, dtype=np.uint64)
    packed_one = np.zeros(1, dtype=np.uint64)

    jit_pack_bits(np.zeros(64, dtype=np.uint8), packed_zero)
    jit_pack_bits(np.ones(64, dtype=np.uint8), packed_one)

    assert packed_zero[0] == 0
    assert packed_one[0] == np.uint64(0xFFFFFFFFFFFFFFFF)


def test_the_first_bit_is_the_lowest_of_its_word() -> None:
    """Bits 0 and 63 of the first word and bit 1 of the second; a rest below 64 bits is left out."""
    stream = np.zeros(140, dtype=np.uint8)
    stream[[0, 63, 65, 130]] = 1
    packed = np.zeros(2, dtype=np.uint64)
    jit_pack_bits(stream, packed)
    assert packed.tolist() == [1 + 2**63, 2]


@pytest.mark.filterwarnings("error")
def test_the_product_counts_the_common_ones_of_all_inputs() -> None:
    """Each neuron adds up, over its inputs and words, the bits that weight and input share."""
    full, low, alternate = 2**64 - 1, 2**32 - 1, 0xAAAAAAAAAAAAAAAA
    weights = np.array([[[full, low], [alternate, 0]], [[0, 1], [full, full]]], dtype=np.uint64)
    inputs = np.array([[full, full], [low, 2**63]], dtype=np.uint64)
    outputs = np.zeros(2)
    jit_vec_mac(weights, inputs, outputs)
    # 64 + 32 + 16 + 0 for the first neuron and 0 + 1 + 32 + 1 for the second.
    assert outputs.tolist() == [112.0, 34.0]
