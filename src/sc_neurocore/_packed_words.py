# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Validated conversion of caller input to packed words

"""One validated conversion of caller input to packed words of a bitstream.

Packed words hold up to 64 bits each and are integers *as given*. A real number
is refused, as its conversion would cut it down to an integer with other bits.

The native bridge and the forward passes above it share this check, so it
stands below both and imports no other part of the package.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray


def as_packed_words(words: Any, name: str) -> NDArray[np.uint64]:
    """Return packed words as a contiguous array of unsigned 64-bit integers.

    Parameters
    ----------
    words : Any
        Integers of any size up to 64 bits, or no elements at all. The words of
        a signed array keep their bits.
    name : str
        Name of the caller's argument, used in the refusal.

    Returns
    -------
    NDArray[np.uint64]
        The words in the shape of the input, and the input itself if it is such
        an array already. A single integer becomes an array of one word.

    Raises
    ------
    TypeError
        If an element is no integer. A Boolean counts as none.
    OverflowError
        If an integer in a sequence is negative or needs more than 64 bits.
    ValueError
        If the input is a nested sequence of unequal lengths.
    """
    given = np.asarray(words)
    if given.dtype.kind not in "iu":
        # NumPy reads a sequence such as [2**64 - 1, 1] as real numbers, so its elements decide.
        elements = np.asarray(words, dtype=object).flat
        if not all(type(word) is int or isinstance(word, np.integer) for word in elements):
            raise TypeError(f"{name} must be integers, got {given.dtype}")
    return np.ascontiguousarray(words, dtype=np.uint64)
