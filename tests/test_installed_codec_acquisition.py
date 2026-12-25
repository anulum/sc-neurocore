# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Installed codec acquisition integrity

"""Verify complete PCM inputs before constructing installed codec workloads."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest

from tools.installed_codec_cases import acquisition


def _write(path: Path, raw: bytes, *, channels: int = 2, rate: int = 8000, width: int = 2) -> None:
    """Build a WAV with an exact data chunk, including partial-frame cases."""
    with wave.open(str(path), "wb") as stream:
        stream.setparams((channels, width, rate, 0, "NONE", "NONE"))
        stream.writeframes(raw)


@pytest.mark.parametrize("size", [9, 10, 11])
def test_acquisition_refuses_incomplete_stereo_frame(tmp_path: Path, size: int) -> None:
    """Never discard a partial channel or sample after two complete frames."""
    path = tmp_path / "partial.wav"
    _write(path, bytes(size))
    with pytest.raises(ValueError, match="incomplete PCM16 frame"):
        acquisition(path)


@pytest.mark.parametrize("damage", ["file", "riff"])
def test_acquisition_refuses_short_data_chunk(tmp_path: Path, damage: str) -> None:
    """A readable whole-frame prefix is insufficient for the declared data size."""
    path = tmp_path / "short.wav"
    _write(path, bytes(12))
    data = path.read_bytes()
    if damage == "file":
        path.write_bytes(data[:-4])
    else:
        path.write_bytes(data[:4] + (len(data) - 12).to_bytes(4, "little") + data[8:])
    with pytest.raises(ValueError, match="truncated PCM16"):
        acquisition(path)


@pytest.mark.parametrize(("size", "width", "rate"), [(0, 2, 3000), (8, 1, 8000), (8, 2, 2999)])
def test_acquisition_requires_high_rate_pcm16(
    tmp_path: Path, size: int, width: int, rate: int
) -> None:
    """Keep the minimum sample rate and sample precision checks."""
    path = tmp_path / "invalid.wav"
    _write(path, bytes(size), width=width, rate=rate)
    with pytest.raises(ValueError, match="nonempty high-rate PCM16"):
        acquisition(path)


@pytest.mark.parametrize("channels", [1, 2, 4])
def test_acquisition_preserves_complete_frames_and_raster(tmp_path: Path, channels: int) -> None:
    """Decode every channel after a padded metadata chunk without changing LIF spikes."""
    path = tmp_path / "recording.wav"
    expected = np.array([[-32768, 0, 32767]] * channels, dtype="<i2").reshape(3, channels)
    _write(path, expected.tobytes(), channels=channels, rate=3000)
    data = path.read_bytes()
    metadata = b"JUNK" + (3).to_bytes(4, "little") + b"abc" + bytes(1)
    body = data[8:36] + metadata + data[36:]
    path.write_bytes(data[:4] + len(body).to_bytes(4, "little") + body)
    raster, samples, rate = acquisition(path)
    assert rate == 3000
    np.testing.assert_array_equal(samples, expected, strict=True)
    np.testing.assert_array_equal(raster, acquisition(None)[0], strict=True)
