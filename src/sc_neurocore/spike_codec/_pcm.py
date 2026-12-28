# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — PCM16 recording headers

"""Read the declared WAV layout consistently across Python versions."""

from __future__ import annotations

import wave
from collections.abc import Iterator
from contextlib import contextmanager
from struct import unpack_from
from typing import BinaryIO

from sc_neurocore.spike_codec.recording_refusals import RecordingRefusal

_PCM = bytes.fromhex("0100000000001000800000aa00389b71")
_FLOAT = bytes.fromhex("0300000000001000800000aa00389b71")


def _extensible_format(header: bytes, size: int, bits: int) -> int:
    """Check the declared extension and map known subformats to WAV format tags."""
    if len(header) < 40:
        raise RecordingRefusal("wav_unreadable", "invalid extensible WAV header")
    extension, valid = unpack_from("<HH", header, 16)
    subformat = header[24:40]
    valid_size = 22 <= extension <= size - 18
    if subformat == _FLOAT:
        if not valid_size or valid != bits:
            raise RecordingRefusal("wav_unreadable", "invalid floating-point WAV precision or size")
        return 3
    if subformat != _PCM:
        return 0xFFFE
    if not valid_size:
        raise RecordingRefusal("wav_unreadable", "invalid PCM16 extension size")
    if valid != bits:
        raise RecordingRefusal("wav_format", "extensible PCM16 requires 16 valid bits per channel")
    return 1


def _format(header: bytes, size: int, width_error: str) -> int:
    """Return the floating frame width or zero for signed PCM16."""
    if len(header) < 16:
        raise RecordingRefusal("wav_unreadable", "invalid WAV format chunk")
    code, channels, rate, speed, alignment, bits = unpack_from("<HHIIHH", header)
    if code == 0xFFFE:
        code = _extensible_format(header, size, bits)
    if code == 3:
        if not (
            channels
            and rate
            and bits in (16, 32, 64)
            and alignment * 8 == channels * bits
            and speed == rate * alignment
        ):
            raise RecordingRefusal("wav_unreadable", "invalid floating-point WAV layout")
        return int(alignment)
    if code != 1 or bits != 16:
        raise RecordingRefusal("wav_format", width_error)
    if not rate or not channels or alignment != 2 * channels:
        raise RecordingRefusal(
            "wav_format", "PCM16 requires a positive rate and two bytes per 16-bit channel"
        )
    if speed != rate * alignment:
        raise RecordingRefusal(
            "wav_unreadable", "PCM16 byte rate disagrees with the frame size and sample rate"
        )
    return 0


def _data_size(source: BinaryIO, width_error: str) -> int:
    """Walk bounded RIFF headers without reading samples or allocating metadata."""
    container = source.read(12)
    if container[:4] != b"RIFF" or container[8:] != b"WAVE":
        raise RecordingRefusal("wav_unreadable", "invalid WAV container")
    end = min(8 + int.from_bytes(container[4:8], "little"), source.seek(0, 2))
    source.seek(12)
    floating = None
    while source.tell() < end:
        chunk = source.read(min(8, end - source.tell()))
        if len(chunk) != 8:
            break
        tag, size = unpack_from("<4sI", chunk)
        start = source.tell()
        if tag == b"data":
            if floating == 0:
                return int(size)
            if floating and size % floating == 0 and start + size <= end:
                raise RecordingRefusal(
                    "wav_float",
                    "This WAV uses floating-point samples. Export it as uncompressed signed 16-bit PCM.",
                )
            break
        if start + size > end:
            break
        if tag == b"fmt ":
            if floating is not None:
                raise RecordingRefusal("wav_unreadable", "repeated WAV format chunk")
            floating = _format(source.read(min(size, 40)), size, width_error)
        source.seek(start + size + size % 2)
    raise RecordingRefusal("wav_unreadable", "invalid or incomplete WAV recording")


@contextmanager
def open_pcm16(
    source: BinaryIO,
    *,
    width_error: str = "WAV input must contain uncompressed signed 16-bit samples",
) -> Iterator[tuple[wave.Wave_read, int]]:
    """Check the encoding before wave.open can round the precision or reject float.

    Parameters
    ----------
    source : BinaryIO
        Seekable WAV stream positioned at the beginning.
    width_error : str, default="WAV input must contain uncompressed signed 16-bit samples"
        Diagnostic for an unsupported integer sample format.

    Yields
    ------
    tuple[wave.Wave_read, int]
        Reader at the first sample and declared audio byte count.

    Raises
    ------
    RecordingRefusal
        The header is damaged, incomplete or does not declare signed PCM16 samples.
    """
    size = _data_size(source, width_error)
    source.seek(0)
    with wave.open(source, "rb") as reader:
        yield reader, size
