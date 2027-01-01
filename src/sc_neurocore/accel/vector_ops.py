# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Packs a uint8 bitstream (0s and 1s) into uint64 integers

"""Packed-bitstream vector operations for stochastic-computing kernels.

This module packs binary streams into ``uint64`` words and provides deterministic
NumPy implementations of Boolean stochastic-computing primitives, unpacking,
and popcount accumulation for tests, CPU execution, and parity checks.
"""

from __future__ import annotations

from typing import Any, Optional, cast

import numpy as np

from sc_neurocore.core.bit_input import as_bit_array


def pack_bitstream(bitstream: np.ndarray[Any, Any] | list[int]) -> np.ndarray[Any, Any]:
    """Pack a uint8 bitstream into uint64 words for 64-way parallel processing.

    Parameters
    ----------
    bitstream : np.ndarray[Any, Any] | list[int]
        Shape (N,) or (Batch, N), uint8, or list[int].
        Input bits valued in ``{0, 1}``, in any boolean, integer or real type. Python
        lists are accepted for the one-dimensional compatibility path.

    Returns
    -------
    np.ndarray[Any, Any]
        Shape (ceil(N / 64),) or (Batch, ceil(N / 64)), uint64.
        The packed 64-bit words.

    Raises
    ------
    ValueError
        If the input holds something else than zeros and ones, or has another number
        of dimensions.
    """
    bits_np = as_bit_array(bitstream, "bitstream", allow_empty=True)

    if bits_np.ndim == 1:
        # 1D case: single bitstream
        length = bits_np.size
        pad_len = (64 - (length % 64)) % 64
        if pad_len > 0:
            bits_np = np.append(bits_np, np.zeros(pad_len, dtype=np.uint8))

        chunks = bits_np.reshape(-1, 64)
        powers = 1 << np.arange(64, dtype=np.uint64)
        packed = cast(
            np.ndarray[Any, Any],
            np.sum(
                chunks * powers,
                axis=1,
                dtype=np.uint64,
                initial=np.uint64(0),
            ),
        )
        return packed

    elif bits_np.ndim == 2:
        # 2D case: batch of bitstreams
        batch_size, length = bits_np.shape
        pad_len = (64 - (length % 64)) % 64

        if pad_len > 0:
            padding = np.zeros((batch_size, pad_len), dtype=np.uint8)
            bits_np = np.concatenate([bits_np, padding], axis=1)

        # Reshape to (batch, num_chunks, 64)
        num_chunks = bits_np.shape[1] // 64
        chunks_2d: np.ndarray[Any, Any] = bits_np.reshape(batch_size, num_chunks, 64)

        powers = 1 << np.arange(64, dtype=np.uint64)
        packed_2d = cast(
            np.ndarray[Any, Any],
            np.sum(
                chunks_2d * powers,
                axis=2,
                dtype=np.uint64,
                initial=np.uint64(0),
            ),
        )
        return packed_2d

    else:
        raise ValueError(f"Expected 1D or 2D array, got {bits_np.ndim}D")


def unpack_bitstream(
    packed: np.ndarray[Any, Any],
    original_length: int,
    original_shape: Optional[tuple[Any, ...]] = None,
) -> np.ndarray[Any, Any]:
    """Unpack uint64 words into a uint8 bitstream, including empty streams.

    Parameters
    ----------
    packed : np.ndarray[Any, Any]
        One- or two-dimensional packed words, least significant bit first.
    original_length : int
        Number of bits in a flat stream, or total bits across the batch.
    original_shape : Optional[tuple[Any, ...]], default=None
        Batch count and bits per row. This overrides the inferred row length.

    Returns
    -------
    np.ndarray[Any, Any]
        Unpacked uint8 bits with the requested flat or per-row length.

    Raises
    ------
    ValueError
        If rank, batch count or length is invalid, or storage is too short.
    MemoryError
        If the requested row length cannot fit numpy.intp or allocation fails.
    """
    if packed.ndim not in (1, 2):
        raise ValueError(f"Expected 1D or 2D packed array, got {packed.ndim}D")
    length = original_length
    if packed.ndim == 2:
        batch_size = packed.shape[0]
        if original_shape is not None:
            if original_shape[0] != batch_size:
                raise ValueError(
                    f"original_shape batch {original_shape[0]} does not match packed batch {batch_size}."
                )
            length = original_shape[1]
        else:
            length = original_length // batch_size if batch_size else 0
    if length < 0:
        raise ValueError("original_length must be nonnegative")
    if length > int(np.iinfo(np.intp).max):
        raise MemoryError("unpacked bitstream cannot be allocated")
    available_words = packed.shape[-1]
    if (packed.ndim == 1 or packed.shape[0]) and available_words < (length + 63) // 64:
        raise ValueError("packed words do not cover original_length")

    if packed.ndim == 1:
        # 1D packed array
        bits = ((packed[:, None] & (1 << np.arange(64, dtype=np.uint64))) > 0).astype(np.uint8)
        unpacked = bits.flatten()
        result: np.ndarray[Any, Any] = unpacked[:length]
        return result

    else:
        # 2D packed array: (batch, num_chunks)
        batch_size, num_chunks = packed.shape
        # Extract bits: (batch, num_chunks, 64)
        bits = ((packed[:, :, None] & (1 << np.arange(64, dtype=np.uint64))) > 0).astype(np.uint8)
        # Reshape to (batch, num_chunks * 64)
        rows = bits.reshape(batch_size, num_chunks * 64)
        if batch_size == 0:
            return np.empty((0, length), dtype=np.uint8)
        result_batch: np.ndarray[Any, Any] = rows[:, :length]
        return result_batch


def vec_and(a_packed: np.ndarray[Any, Any], b_packed: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """Bitwise-AND two packed arrays, realising stochastic multiplication."""
    result: np.ndarray[Any, Any] = np.bitwise_and(a_packed, b_packed)
    return result


def vec_xnor(
    a_packed: np.ndarray[Any, Any], b_packed: np.ndarray[Any, Any]
) -> np.ndarray[Any, Any]:
    """Bitwise XNOR on packed arrays. SC bipolar multiplication: P(A XNOR B) = P(A)*P(B) + (1-P(A))*(1-P(B))."""
    result: np.ndarray[Any, Any] = ~np.bitwise_xor(a_packed, b_packed)
    return result


def vec_not(packed: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """Bitwise NOT on packed arrays. SC complement: P(NOT A) = 1 - P(A)."""
    result: np.ndarray[Any, Any] = ~packed
    return result


def vec_mux(
    select_packed: np.ndarray[Any, Any],
    a_packed: np.ndarray[Any, Any],
    b_packed: np.ndarray[Any, Any],
) -> np.ndarray[Any, Any]:
    """Bitwise MUX on packed arrays. SC scaled addition: P(out) = P(sel)*P(A) + (1-P(sel))*P(B).

    When sel is a Bernoulli(0.5) stream, this computes the average (A+B)/2.
    """
    result: np.ndarray[Any, Any] = (select_packed & a_packed) | (~select_packed & b_packed)
    return result


def vec_popcount(packed: np.ndarray[Any, Any]) -> int:
    """Count the total set bits in a packed array, for integration/accumulation."""
    # Using numpy's ability to cast to specialized types or simple lookup?
    # Actually, Python 3.10+ int.bit_count() is fast, but for numpy arrays:
    # We can use a trick or just loop if C-extension isn't available.
    # A generic parallel popcount on uint64 in pure numpy is tricky without looping or lookup tables.
    # However, we can map to python int and sum.

    # For speed in pure python/numpy env without heavy deps:
    # Use binary decomposition for vectorized popcount
    x = packed.copy()
    x -= (x >> 1) & 0x5555555555555555
    x = (x & 0x3333333333333333) + ((x >> 2) & 0x3333333333333333)
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0F
    x = (x * 0x0101010101010101) >> 56
    return int(np.sum(x, dtype=np.uint64, initial=np.uint64(0)))
