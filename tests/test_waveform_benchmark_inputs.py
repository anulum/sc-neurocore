# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — PCM input checks for waveform and spike measurements

"""Require complete PCM frames before running a recording comparison."""

from __future__ import annotations

import subprocess
import sys
import wave
from pathlib import Path

import pytest

from tools.host_limits import time_limit

from benchmarks.bench_waveform_stream_fixture import read_pcm16


def _write(path: Path, data: bytes, channels: int = 2, width: int = 2) -> None:
    """Write a WAV whose data chunk contains exactly the supplied bytes."""
    with wave.open(str(path), "wb") as stream:
        stream.setparams((channels, width, 8000, 0, "NONE", "NONE"))
        stream.writeframes(data)


@pytest.mark.parametrize("channels", [1, 2, 6])
def test_benchmark_reads_every_pcm_sample(tmp_path: Path, channels: int) -> None:
    """Retain sample order and signed extremes for all channels."""
    path = tmp_path / "example.wav"
    raw = b"\x00\x80\xff\x7f\x00\x00" * channels
    _write(path, raw, channels)
    assert read_pcm16(path) == (raw, channels, 8000)


@pytest.mark.parametrize(("size", "width"), [(0, 2), (9, 2), (10, 2), (8, 1)])
def test_benchmark_refuses_invalid_pcm(tmp_path: Path, size: int, width: int) -> None:
    """Reject empty input, partial samples, partial frames and the wrong precision."""
    path = tmp_path / "example.wav"
    _write(path, bytes(size), width=width)
    with pytest.raises(ValueError, match="PCM16"):
        read_pcm16(path)


def test_benchmark_refuses_truncated_pcm(tmp_path: Path) -> None:
    """Even a whole-frame prefix is insufficient if the chunk promises more."""
    path = tmp_path / "example.wav"
    _write(path, bytes(12))
    path.write_bytes(path.read_bytes()[:-4])
    with pytest.raises(ValueError, match="truncated PCM16"):
        read_pcm16(path)


@pytest.mark.parametrize("runner", ["bench_waveform_container", "bench_spike_event_stream"])
def test_benchmark_refuses_partial_frame_before_measuring(tmp_path: Path, runner: str) -> None:
    """Do not read the second input or overwrite a report after an incomplete frame."""
    script = Path(__file__).resolve().parents[1] / "benchmarks" / f"{runner}.py"
    path = tmp_path / "partial.wav"
    _write(path, bytes(10))
    output = tmp_path / "results.json"
    output.write_bytes(b"{}")
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--wav",
            str(path),
            "--edf",
            str(tmp_path / "absent.edf"),
            "--output",
            str(output),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=time_limit(60),
    )
    assert result.returncode != 0
    assert "complete PCM16 frames" in result.stderr, result.stderr
    assert output.read_bytes() == b"{}"
