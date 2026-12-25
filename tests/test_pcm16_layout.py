# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Declared precision and frame layout of WAV recordings

"""Exercise the same WAV layouts through all three recording entry points."""

from __future__ import annotations

from pathlib import Path
from struct import pack

import numpy as np
import pytest

from benchmarks.bench_waveform_stream_fixture import read_pcm16
from sc_neurocore.cli import main
from tools.installed_codec_cases import acquisition


def _chunk(tag: bytes, body: bytes) -> bytes:
    """Append a pad byte to odd chunks without counting it in the chunk size."""
    return tag + pack("<I", len(body)) + body + bytes(len(body) % 2)


def _stereo(
    path: Path, bits: int, alignment: int, rate: int, valid: int | None, extension: int
) -> bytes:
    """Write signed extremes and interleaved samples after optional metadata."""
    code = 1 if valid is None else 0xFFFE
    fmt = pack("<HHIIHH", code, 2, rate, rate * 4, alignment, bits)
    if valid is not None:
        fmt += pack("<HHI", extension, valid, 3)
        fmt += bytes.fromhex("0100000000001000800000aa00389b71")
    samples = pack("<hhhh", -32768, 32767, -2, 1) * 256
    body = b"WAVE" + _chunk(b"JUNK", b"odd") + _chunk(b"fmt ", fmt)
    body += _chunk(b"LIST", b"INFO") + _chunk(b"data", samples)
    path.write_bytes(_chunk(b"RIFF", body))
    return samples


@pytest.mark.parametrize(
    ("bits", "alignment", "rate", "valid", "extension"),
    [
        (9, 4, 8000, None, 0),
        (12, 4, 8000, None, 0),
        (15, 4, 8000, None, 0),
        (16, 2, 8000, None, 0),
        (16, 4, 0, None, 0),
        (16, 4, 8000, 12, 22),
        (16, 4, 8000, 17, 22),
        (16, 4, 8000, 16, 21),
        (16, 4, 8000, 16, 23),
    ],
)
def test_refuse_inconsistent_pcm16_layout(
    tmp_path: Path, bits: int, alignment: int, rate: int, valid: int | None, extension: int
) -> None:
    """Refuse incompatible headers before publication or measurement."""
    source, output = tmp_path / "signal.wav", tmp_path / "signal.sc"
    _stereo(source, bits, alignment, rate, valid, extension)
    output.write_bytes(b"preserve")
    assert (
        main(
            [
                "codec",
                "encode",
                str(source),
                str(output),
                "--codec",
                "lossless_stream",
                "--backend",
                "python",
                "--force",
            ]
        )
        == 1
    )
    assert output.read_bytes() == b"preserve"
    with pytest.raises(ValueError, match="PCM16"):
        read_pcm16(source)
    with pytest.raises(ValueError, match="PCM16"):
        acquisition(source)


@pytest.mark.parametrize("valid", [None, 16])
def test_pcm16_layout_preserves_audio_position(tmp_path: Path, valid: int | None) -> None:
    """Keep every sample across padded chunks in classic and extensible PCM."""
    source, output = tmp_path / "signal.wav", tmp_path / "signal.sc"
    raw = _stereo(source, 16, 4, 8000, valid, 22)
    assert read_pcm16(source) == (raw, 2, 8000)
    _, samples, rate = acquisition(source)
    assert rate == 8000 and samples.shape == (512, 2) and samples.tobytes() == raw
    restored = tmp_path / "decoded.npy"
    assert (
        main(
            [
                "codec",
                "encode",
                str(source),
                str(output),
                "--codec",
                "lossless_stream",
                "--backend",
                "python",
                "--frame-rows",
                "97",
            ]
        )
        == 0
    )
    assert main(["codec", "decode", str(output), str(restored), "--backend", "python"]) == 0
    np.testing.assert_array_equal(np.load(restored, allow_pickle=False), samples, strict=True)
