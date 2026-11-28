# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Sobol low-discrepancy sequence (ported from tinysc_riscv/sobol.rs)

"""Sobol low-discrepancy sequence generator for SC bitstream decorrelation.

Provides better uniformity than LFSR-16 at the cost of slightly more
compute per step. Uses Gray-code acceleration for O(1) per-sample
generation (no matrix multiply needed).
"""

from __future__ import annotations

from typing import Any

import numpy as np


# Joe and Kuo, D(6), dimensions 2..16:
# https://web.maths.unsw.edu.au/~fkuo/sobol/new-joe-kuo-6.21201
_JOE_KUO = (
    (1, 0, (1,)),
    (2, 1, (1, 3)),
    (3, 1, (1, 3, 1)),
    (3, 2, (1, 1, 1)),
    (4, 1, (1, 1, 3, 3)),
    (4, 4, (1, 3, 5, 13)),
    (5, 2, (1, 1, 5, 5, 17)),
    (5, 4, (1, 1, 5, 5, 5)),
    (5, 7, (1, 1, 7, 11, 19)),
    (5, 11, (1, 1, 5, 1, 1)),
    (5, 13, (1, 1, 1, 3, 11)),
    (5, 14, (1, 3, 5, 5, 31)),
    (6, 1, (1, 3, 3, 9, 7, 49)),
    (6, 13, (1, 1, 1, 15, 21, 21)),
    (6, 16, (1, 3, 1, 13, 27, 49)),
)


def sobol_direction_numbers(dimension: int = 1) -> tuple[int, ...]:
    """Return the sixteen Joe-Kuo direction words for one coordinate.

    Parameters
    ----------
    dimension : int, default 1
        Coordinate from 1 to 16, inclusive. Booleans are refused.

    Returns
    -------
    tuple[int, ...]
        Sixteen unsigned 16-bit direction words, most significant first.

    Raises
    ------
    ValueError
        If the coordinate is not a supported non-boolean integer.
    """
    if isinstance(dimension, bool) or not isinstance(dimension, int) or not 1 <= dimension <= 16:
        raise ValueError("dimension must be an integer from 1 to 16")
    if dimension == 1:
        return tuple(1 << (15 - index) for index in range(16))
    degree, coefficients, initial = _JOE_KUO[dimension - 2]
    words = [value << (15 - index) for index, value in enumerate(initial)]
    for index in range(degree, 16):
        value = words[index - degree] ^ (words[index - degree] >> degree)
        for offset in range(1, degree):
            if coefficients & (1 << (degree - 1 - offset)):
                value ^= words[index - offset]
        words.append(value)
    return tuple(words)


class SobolGenerator:
    """Sobol coordinate generator with 16-bit resolution.

    Parameters
    ----------
    seed : int, default 0
        Initial digital shift, retaining the existing unsigned 16-bit contract.
    dimension : int, default 1
        Joe-Kuo coordinate from 1 to 16, inclusive. The default preserves the
        existing first-advance convention and 32-bit sample counter.
    """

    DIRECTION_NUMBERS = np.array(
        [
            0x8000,
            0x4000,
            0x2000,
            0x1000,
            0x0800,
            0x0400,
            0x0200,
            0x0100,
            0x0080,
            0x0040,
            0x0020,
            0x0010,
            0x0008,
            0x0004,
            0x0002,
            0x0001,
        ],
        dtype=np.uint16,
    )

    def __init__(self, seed: int = 0, dimension: int = 1) -> None:
        self.DIRECTION_NUMBERS = np.array(sobol_direction_numbers(dimension), dtype=np.uint16)
        self._reg = np.uint16(seed)
        self._index = np.uint32(0)

    def step(self) -> int:
        """Advance by one step, return the next Sobol value in [0, 65535]."""
        c = 0
        idx = int(self._index)
        if idx > 0:
            c = (idx & -idx).bit_length() - 1
        if c < 16:
            self._reg ^= self.DIRECTION_NUMBERS[c]
        self._index += np.uint32(1)
        return int(self._reg)

    def encode(self, threshold: int, length: int) -> np.ndarray[Any, Any]:
        """Encode a probability into packed u64 words using Sobol sequence.

        Parameters
        ----------
        threshold : int
            Value in [0, 65535]. Each Sobol sample < threshold becomes a 1-bit.
        length : int
            Number of bits in the bitstream.

        Returns
        -------
        np.ndarray[Any, Any]
            Packed u64 bitstream array.
        """
        n_words = (length + 63) // 64
        out = np.zeros(n_words, dtype=np.uint64)
        for i in range(length):
            val = self.step()
            if val < threshold:
                out[i // 64] |= np.uint64(1) << np.uint64(i % 64)
        return out

    def reset(self, seed: int = 0) -> None:
        """Reset to initial state."""
        self._reg = np.uint16(seed)
        self._index = np.uint32(0)
