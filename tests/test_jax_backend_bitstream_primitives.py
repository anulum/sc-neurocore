# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — JAX bitstream packing and popcount contracts

"""Verify JAX bitstream packing, popcount values, and input validation."""

from typing import Any

import numpy as np
import pytest

pytest.importorskip("jax")

from tests.jax_backend_support import jax_pack_bitstream, jax_popcount, to_host


def test_jax_pack_bitstream_1d() -> None:
    """The first bit is the lowest one of the word."""
    bits = np.array([1, 0, 1, 1, 0, 0, 0, 0], dtype=np.uint8)
    packed_np = to_host(jax_pack_bitstream(bits))
    assert packed_np.shape == (1,)
    assert packed_np[0] == 13


def test_jax_pack_bitstream_2d_binary_matrix() -> None:
    """Each row is a stream of its own."""
    bits = np.array([[1, 0, 1, 1], [0, 1, 0, 1]], dtype=np.uint8)
    packed_np = to_host(jax_pack_bitstream(bits))
    assert packed_np.shape == (2, 1)
    assert packed_np[0, 0] == 13
    assert packed_np[1, 0] == 10


@pytest.mark.parametrize(
    "bits",
    [
        np.array([1, 0, 2, 1], dtype=np.uint8),
        np.array([1.0, 0.0, 0.25, 1.0], dtype=np.float32),
        np.array([True, False, True, False], dtype=np.bool_),
    ],
)
def test_jax_pack_bitstream_rejects_non_uint8_binary_streams(bits: Any) -> None:
    """Only zeros and ones of the type uint8 are a stream."""
    with pytest.raises(ValueError, match="uint8 binary"):
        jax_pack_bitstream(bits)


@pytest.mark.parametrize("length", [63, 64, 65, 128])
def test_jax_pack_bitstream_puts_the_first_bit_lowest(length: int) -> None:
    """The words of a long stream are the ones that NumPy packs, also at a full word."""
    bits = np.random.default_rng(length).integers(0, 2, (3, length), dtype=np.uint8)
    padded = np.zeros((3, -(-length // 64) * 64), dtype=np.uint8)
    padded[:, :length] = bits
    expected = np.packbits(padded, axis=1, bitorder="little").view("<u8")
    assert np.array_equal(to_host(jax_pack_bitstream(bits)), expected)
    assert np.array_equal(to_host(jax_pack_bitstream(bits[0])), expected[0])


@pytest.mark.parametrize("shape", [(), (1, 1, 4)])
def test_jax_pack_bitstream_rejects_other_dimensions(shape: tuple[int, ...]) -> None:
    """Only one stream or a batch of streams can be packed."""
    with pytest.raises(ValueError, match=f"Expected 1-D or 2-D, got {len(shape)}-D"):
        jax_pack_bitstream(np.ones(shape, dtype=np.uint8))


def test_jax_pack_bitstream_rejects_empty_streams() -> None:
    """A stream without bits is refused."""
    with pytest.raises(ValueError, match="empty"):
        jax_pack_bitstream(np.array([], dtype=np.uint8))


def test_jax_popcount() -> None:
    """The count is the number of ones of each word."""
    counts_np = to_host(jax_popcount(np.array([13, 255, 0], dtype=np.uint64)))
    assert counts_np[0] == 3
    assert counts_np[1] == 8
    assert counts_np[2] == 0


@pytest.mark.parametrize(
    "packed",
    [
        np.array([13, 255], dtype=np.int64),
        np.array([13.0, 255.0], dtype=np.float64),
        np.array([], dtype=np.uint64),
    ],
)
def test_jax_popcount_rejects_non_uint64_or_empty_inputs(packed: Any) -> None:
    """Only words of the type uint64 are counted."""
    with pytest.raises(ValueError, match="uint64"):
        jax_popcount(packed)
