# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — SHA-256 commitment to an array, its element type and its shape

"""Commit to an array so that nothing else can be opened in its place.

The bytes of an array do not say what it holds: the same sixteen bytes are sixteen entries of
one type and eight of another. A digest of the bytes alone can therefore be opened as an array with
other values. The digest made here covers the element type and the shape as well. Every part but the
last is preceded by its length, so no byte can move from the nonce into the array.

Two arrays have the same commitment exactly when their type, shape, bytes and nonce are the same. That
is more than being equal: 0.0 and -0.0, or the same numbers in another byte order, are other bytes.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np


def array_commitment(data: np.ndarray[Any, Any], nonce: bytes = b"") -> str:
    """Return the SHA-256 commitment to an array of numbers or truth values.

    Parameters
    ----------
    data : np.ndarray[Any, Any]
        The array. Its element type, its shape and its entries in C order are hashed.
    nonce : bytes, default=b''
        Random bytes that keep a short or guessable array from being found by trying all
        candidates. Whoever checks the opening needs them as well.

    Returns
    -------
    str
        The digest in hexadecimal.

    Raises
    ------
    ValueError
        If the entries are neither numbers nor truth values. The bytes of such an array can be
        addresses of Python objects, which say nothing about its content. Long doubles are refused
        too: they contain unused bytes, so equal arrays would have different commitments.
    """
    if data.dtype.kind not in "biufc" or data.dtype.char in "gG":
        raise ValueError(f"cannot commit to an array of element type {data.dtype}")
    digest = hashlib.sha256()
    for part in (nonce, f"{data.dtype.str}{data.shape}".encode()):
        digest.update(len(part).to_bytes(8, "big"))
        digest.update(part)
    digest.update(data.tobytes())
    return digest.hexdigest()
