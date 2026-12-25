# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — PCM16 recording headers

"""Verify the exact PCM layout after the standard WAV reader opens a file."""

from __future__ import annotations

from struct import unpack
from typing import BinaryIO


def pcm16_data_size(source: BinaryIO) -> int:
    """Check PCM16 format chunks and return the declared audio size.

    Parameters
    ----------
    source : BinaryIO
        Seekable WAV file positioned at the first audio byte by wave.open.

    Returns
    -------
    int
        Number of bytes in the data chunk, with the audio position restored.

    Raises
    ------
    ValueError
        The sampling clock, channel layout or declared precision is invalid.
    """
    audio = source.tell()
    # wave rounds bits up to bytes and omits the valid-bit count. Walk only
    # the pre-audio chunk headers, skipping metadata and its RIFF pad byte.
    source.seek(12)
    while source.tell() < audio - 8:
        tag, size = unpack("<4sI", source.read(8))
        start = source.tell()
        if tag == b"fmt ":
            code, channels, rate, _, alignment, bits = unpack("<HHIIHH", source.read(16))
            if not rate or alignment != 2 * channels or bits != 16:
                raise ValueError("PCM16 requires a positive rate and two bytes per 16-bit channel")
            if code == 0xFFFE:
                extension, valid = unpack("<HH", source.read(4))
                if not 22 <= extension <= size - 18 or valid != 16:
                    raise ValueError("extensible PCM16 requires 16 valid bits per channel")
        source.seek(start + size + size % 2)
    source.seek(audio - 4)
    return int.from_bytes(source.read(4), "little")
