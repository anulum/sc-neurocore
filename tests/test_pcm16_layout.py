# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Declared precision and frame layout of WAV recordings

"""Exercise the same WAV layouts through all three recording entry points."""

from __future__ import annotations

import json
from pathlib import Path
from struct import pack

import numpy as np
import pytest

from benchmarks.bench_waveform_stream_fixture import read_pcm16
from sc_neurocore.cli import main
from sc_neurocore.spike_codec.recording_refusals import RecordingRefusal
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


@pytest.mark.parametrize("bits", [16, 32, 64])
@pytest.mark.parametrize("extensible", [False, True])
def test_float_is_never_pcm16(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], bits: int, extensible: bool
) -> None:
    """Refuse floating samples even when the width alone would pass for PCM16."""
    source, output = tmp_path / "signal.wav", tmp_path / "signal.sc"
    alignment = bits // 4
    fmt = pack("<HHIIHH", 0xFFFE if extensible else 3, 2, 8000, 8000 * alignment, alignment, bits)
    if extensible:
        fmt += pack("<HHI", 22, bits, 3) + bytes.fromhex("0300000000001000800000aa00389b71")
    body = b"WAVE" + _chunk(b"JUNK", b"odd") + _chunk(b"fmt ", fmt)
    source.write_bytes(_chunk(b"RIFF", body + _chunk(b"data", bytes(4 * alignment))))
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
    reason = "floating-point"
    assert reason in json.loads(capsys.readouterr().err)["error"]
    assert output.read_bytes() == b"preserve"
    with pytest.raises(ValueError, match=reason):
        read_pcm16(source)
    with pytest.raises(ValueError, match=reason):
        acquisition(source)


@pytest.mark.parametrize(
    "chunks",
    [
        _chunk(b"fmt ", b"short"),
        _chunk(b"fmt ", pack("<HHIIHH", 3, 2, 8000, 32000, 4, 32)),
        _chunk(b"fmt ", pack("<HHIIHH", 0xFFFE, 2, 8000, 32000, 4, 16)),
        _chunk(b"fmt ", pack("<HHIIHH", 1, 2, 8000, 32000, 4, 16)) * 2,
        _chunk(
            b"fmt ",
            pack("<HHIIHH", 0xFFFE, 2, 8000, 32000, 4, 16) + pack("<HHI", 22, 16, 3) + bytes(16),
        ),
        b"JUNK" + pack("<I", 1024),
        b"bad",
        b"",
    ],
)
def test_inconsistent_wav_headers_cannot_publish_audio(tmp_path: Path, chunks: bytes) -> None:
    """Do not infer PCM from damaged format metadata or an unknown subformat."""
    source = tmp_path / "invalid.wav"
    source.write_bytes(_chunk(b"RIFF", b"WAVE" + chunks + _chunk(b"data", bytes(8))))
    with pytest.raises(ValueError):
        read_pcm16(source)


@pytest.mark.parametrize("body", [b"broken", b"WAVE", b"WAVEfmt "])
def test_missing_audio_header_is_unreadable(tmp_path: Path, body: bytes) -> None:
    """Refuse non-WAVE RIFF files and incomplete chunk headers without a traceback."""
    source = tmp_path / "incomplete.wav"
    source.write_bytes(_chunk(b"RIFF", body))
    with pytest.raises(ValueError, match="invalid"):
        read_pcm16(source)


@pytest.mark.parametrize(
    "fmt",
    [
        pack("<HHIIHH", 1, 2, 8000, 0, 4, 16),
        pack("<HHIIHH", 0xFFFE, 2, 8000, 31999, 4, 16)
        + pack("<HHI", 22, 16, 3)
        + bytes.fromhex("0100000000001000800000aa00389b71"),
        pack("<HHIIHH", 0xFFFE, 2, 8000, 64000, 8, 32)
        + pack("<HHI", 22, 16, 3)
        + bytes.fromhex("0300000000001000800000aa00389b71"),
    ],
    ids=["zero-byte-rate", "inconsistent-byte-rate", "invalid-float-precision"],
)
def test_damaged_wav_layout_is_not_a_conversion_request(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], fmt: bytes
) -> None:
    """Refuse damaged PCM and float layouts without recommending a format conversion."""
    source, output = tmp_path / "signal.wav", tmp_path / "signal.sc"
    body = b"WAVE" + _chunk(b"fmt ", fmt) + _chunk(b"data", bytes(2048))
    source.write_bytes(_chunk(b"RIFF", body))
    output.write_bytes(b"preserve")
    command = ["codec", "encode", str(source), str(output), "--codec", "lossless_stream"]
    assert main([*command, "--backend", "python", "--force"]) == 1
    assert output.read_bytes() == b"preserve"
    error = json.loads(capsys.readouterr().err)["error"]
    for reader in (read_pcm16, acquisition):
        with pytest.raises(RecordingRefusal) as refused:
            reader(source)
        assert refused.value.reason == "wav_unreadable"
        assert str(refused.value) in error


def test_wrong_integer_width_keeps_each_reader_diagnostic(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Keep the file name in the benchmark error and the accepted format in the CLI."""
    source, output = tmp_path / "wide.wav", tmp_path / "wide.sc"
    fmt = pack("<HHIIHH", 1, 2, 8000, 48000, 6, 24)
    body = b"WAVE" + _chunk(b"fmt ", fmt) + _chunk(b"data", bytes(3072))
    source.write_bytes(_chunk(b"RIFF", body))
    command = ["codec", "encode", str(source), str(output), "--codec", "lossless_stream"]
    assert main([*command, "--backend", "python"]) == 1
    assert not output.exists()
    message = json.loads(capsys.readouterr().err)["error"]
    assert "WAV input must contain uncompressed signed 16-bit samples" in message
    with pytest.raises(RecordingRefusal, match=r"wide\.wav: expected uncompressed PCM16"):
        read_pcm16(source)
    with pytest.raises(RecordingRefusal, match="expected a nonempty high-rate PCM16 recording"):
        acquisition(source)
