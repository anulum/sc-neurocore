# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Damaged recordings on the command line

"""Damage recordings at any place and require a typed refusal instead of a crash."""

from __future__ import annotations

import hashlib
import io
import json
import wave
from pathlib import Path

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from sc_neurocore.cli import main
from sc_neurocore.cli.codec.recording import RecordingOptions, decode_recording, encode_recording
from sc_neurocore.spike_codec import list_codec_descriptors
from sc_neurocore.spike_codec.recording_refusals import RecordingRefusal, refused_as

_RASTER = np.random.default_rng(5).integers(0, 2, (60, 3), dtype=np.int8)
_VARIANTS = [
    (codec.name, variant.name) for codec in list_codec_descriptors() for variant in codec.variants
]


def _npy() -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, _RASTER)
    return buffer.getvalue()


def _wav() -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(3)
        writer.setsampwidth(2)
        writer.setframerate(1000)
        writer.writeframes(_RASTER.astype("<i2").tobytes())
    return buffer.getvalue()


def _csv() -> bytes:
    lines = [f"{sample},{channel}" for sample, channel in np.argwhere(_RASTER)]
    return ("sample,channel\n" + "\n".join(lines) + "\n").encode()


_SOURCES = {
    "recording.npy": (_npy(), RecordingOptions(codec="aer")),
    "recording.wav": (_wav(), RecordingOptions(codec="lossless_stream")),
    "recording.csv": (_csv(), RecordingOptions(codec="aer", rows=60, channels=3)),
}


@settings(
    max_examples=150, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
@given(
    name=st.sampled_from(sorted(_SOURCES)),
    changes=st.lists(st.tuples(st.integers(0, 200), st.binary(max_size=3)), max_size=4),
    length=st.integers(0, 2000),
)
def test_a_recording_damaged_anywhere_is_encoded_or_refused(
    tmp_path: Path, name: str, changes: list[tuple[int, bytes]], length: int
) -> None:
    """No damage to a source file gets past the readers as another kind of fault."""
    original, options = _SOURCES[name]
    data = bytearray(original)
    for place, replacement in changes:
        data[place : place + 1] = replacement
    source, packed = tmp_path / name, tmp_path / "packed.sccf"
    source.write_bytes(bytes(data[:length]))
    packed.unlink(missing_ok=True)

    try:
        encode_recording(source, packed, options, backend="python")
    except RecordingRefusal as refusal:
        assert refusal.reason and str(refusal)
        assert not packed.exists()
    else:
        assert decode_recording(packed, backend="python").header.codec == options.codec


@pytest.mark.parametrize(("codec", "variant"), _VARIANTS)
def test_a_codec_file_damaged_anywhere_is_decoded_or_refused(
    tmp_path: Path, codec: str, variant: str
) -> None:
    """Every codec turns a changed packet away in a typed refusal, checksum or not."""
    source, packed = tmp_path / "recording.npy", tmp_path / "packed.sccf"
    source.write_bytes(_npy())
    options = RecordingOptions(codec=codec, variant=variant, sample_rate_hz=30_000, frame_rows=30)
    encode_recording(source, packed, options, backend="python")
    original = packed.read_bytes()
    draw = np.random.default_rng(11)

    refused = 0
    for _ in range(60):
        data = bytearray(original[:-32])
        data[int(draw.integers(13, len(data)))] = int(draw.integers(0, 256))
        packed.write_bytes(bytes(data) + hashlib.sha256(data).digest())
        try:
            decode_recording(packed, backend="python")
        except RecordingRefusal:
            refused += 1
    assert refused > 0


def test_a_damaged_array_header_is_an_error_line_and_not_a_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The console names NumPy's own fault for a header its parser cannot tokenize."""
    source = tmp_path / "recording.npy"
    source.write_bytes(_npy().replace(b"'shape'", b"(shape'"))

    status = main(["codec", "encode", "--codec", "aer", str(source), str(tmp_path / "out.sccf")])

    answer = json.loads(capsys.readouterr().err)
    assert status == 1
    assert answer["type"] == "TokenError" and "unterminated" in answer["error"]
    assert not (tmp_path / "out.sccf").exists()


def test_a_fault_without_words_is_named_by_its_type() -> None:
    """The first refusal keeps its reason, and an empty fault is not an empty message."""
    with (
        pytest.raises(RecordingRefusal, match="^EOFError$") as named,
        refused_as("wav_unreadable", EOFError),
    ):
        raise EOFError
    assert (named.value.reason, named.value.fault_type) == ("wav_unreadable", "EOFError")

    with (
        pytest.raises(RecordingRefusal, match="^no runs$") as kept,
        refused_as("codec_samples"),
    ):
        raise RecordingRefusal("legacy_rle_runs", "no runs")
    assert (kept.value.reason, kept.value.fault_type) == ("legacy_rle_runs", "ValueError")

    with pytest.raises(LookupError), refused_as("codec_samples"):
        raise LookupError("not a refusal")
