# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Recording metadata compatibility

"""Verify that recording writers only publish metadata their readers accept."""

import json
import struct
import wave
from dataclasses import replace
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest

from sc_neurocore.cli.codec.file import CodecFileHeader, read_codec_header, write_codec_file
from sc_neurocore.cli.codec.recording import (
    RecordingOptions,
    decode_recording,
    encode_recording,
    encode_recording_windows,
)


@pytest.mark.parametrize(
    "options",
    [
        RecordingOptions("streaming", frame_rows=True),
        RecordingOptions("streaming", sample_rate_hz=True),
    ],
)
def test_boolean_metadata_preserves_existing_recording(
    tmp_path: Path, options: RecordingOptions
) -> None:
    """Reject a Boolean before overwriting a valid, decodable recording."""
    source = tmp_path / "input.npy"
    target = tmp_path / "output.sc-codec"
    samples = np.array([[0, 1], [1, 0], [0, 0]], dtype=np.int8)
    np.save(source, samples)
    valid = RecordingOptions("streaming", frame_rows=1, sample_rate_hz=1)
    original = encode_recording(source, target, valid, backend="python")
    saved = target.read_bytes()
    with pytest.raises(ValueError, match="metadata types"):
        encode_recording(source, target, options, backend="python", overwrite=True)
    assert target.read_bytes() == saved
    assert decode_recording(target, backend="python").header == original.header
    assert set(tmp_path.iterdir()) == {source, target}


def test_raster_counts_and_options_obey_the_reader_types() -> None:
    """Check integer geometry and recheck mutable options before writing the prefix."""
    header = CodecFileHeader("streaming", "lossless", 1, 1, 1, None, {})
    with pytest.raises(ValueError, match="metadata types"):
        replace(header, rows=True)
    with pytest.raises(ValueError, match="metadata types"):
        replace(header, channels=True)
    stream = BytesIO()
    header.options["groups"] = True
    with pytest.raises(ValueError, match="metadata types"):
        write_codec_file(stream, header, [])
    assert stream.tell() == 0
    header.options.clear()
    write_codec_file(stream, header, [b"data"])
    stream.seek(0)
    assert read_codec_header(stream)[0] == header


def test_wav_rate_must_be_an_integer_before_header_comparison(tmp_path: Path) -> None:
    """A Boolean must not match the integer frequency of a one-hertz recording."""
    source = tmp_path / "input.wav"
    target = tmp_path / "output.sc-codec"
    with wave.open(str(source), "wb") as writer:
        writer.setparams((1, 2, 1, 0, "NONE", "not compressed"))
        writer.writeframes(struct.pack("<hhh", -1, 0, 1))
    options = RecordingOptions("lossless_stream", sample_rate_hz=1)
    original = encode_recording(source, target, options, backend="python")
    saved = target.read_bytes()
    with pytest.raises(ValueError, match="metadata types"):
        encode_recording(
            source, target, replace(options, sample_rate_hz=True), backend="python", overwrite=True
        )
    assert target.read_bytes() == saved
    assert decode_recording(target, backend="python").header == original.header


def test_progress_cannot_change_the_published_options(tmp_path: Path) -> None:
    """Keep the encoder and its receipt independent of caller mutations."""
    target = tmp_path / "output.sc-codec"
    header = CodecFileHeader("streaming", "lossless", 4, 1, 2, None, {"window_size": 2})

    def update(current: int, total: int) -> None:
        """Simulate changing caller settings for a subsequent recording."""
        header.options["window_size"] = 3

    samples = np.array([[0], [1]], dtype=np.int8)
    result = encode_recording_windows(
        target, header, [samples, samples], backend="python", progress=update
    )
    assert header.options["window_size"] == 3
    decoded = decode_recording(target, backend="python")
    assert decoded.header.options == {"window_size": 2}
    assert result.header == decoded.header
    header.options.clear()
    assert result.header == decoded.header


@pytest.mark.parametrize("field", ["rows", "channels", "frame_rows", "sample_rate_hz", "options"])
def test_reader_refuses_boolean_metadata(field: str) -> None:
    """Exercise malformed wire input independently of the guarded writer."""
    values: dict[str, object] = dict(
        codec="streaming",
        variant="lossless",
        rows=1,
        channels=1,
        frame_rows=1,
        sample_rate_hz=1,
        options={},
    )
    values[field] = {"window_size": True} if field == "options" else True
    raw = json.dumps(values).encode()
    stream = BytesIO(b"SC-CODEC\x01" + struct.pack("!I", len(raw)) + raw)
    with pytest.raises(ValueError, match="metadata types"):
        read_codec_header(stream)
