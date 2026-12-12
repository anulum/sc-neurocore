# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Recording codec consumer contract

"""Exercise recording service callbacks, file interoperability and cancellation."""

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, BinaryIO
import weakref

import numpy as np
import pytest

from sc_neurocore.cli import main
from sc_neurocore.cli.codec.file import CodecFileHeader, write_codec_file
from sc_neurocore.cli.codec.recording import (
    RecordingOptions,
    decode_recording,
    encode_recording,
    encode_recording_windows,
)
from sc_neurocore.cli.codec.samples import Samples
from tools.installed_codec_cases import acquisition


def test_recording_callbacks_preserve_partial_windows_and_console_exports(tmp_path: Path) -> None:
    """Observe real input offsets and export a service recording through the console."""
    _, waveform, rate = acquisition(None)
    source = tmp_path / "acquisition.npy"
    packet = tmp_path / "recording.sc-codec"
    exported = tmp_path / "export.npy"
    np.save(source, waveform, allow_pickle=False)

    expected_starts = list(range(0, len(waveform), 257))
    expected_progress = [
        (min(start + 257, len(waveform)), len(waveform)) for start in expected_starts
    ]
    encoded_rows: list[tuple[int, int]] = []
    decoded_rows: list[tuple[int, int]] = []
    preview_starts: list[int] = []

    def preview(start: int, fields: Mapping[str, Samples]) -> None:
        preview_starts.append(start)
        values = fields["waveform"]
        assert not values.flags.writeable
        np.testing.assert_array_equal(values, waveform[start : start + len(values)])

    encoded = encode_recording(
        source,
        packet,
        RecordingOptions("lossless_stream", frame_rows=257, sample_rate_hz=rate),
        backend="python",
        progress=lambda current, total: encoded_rows.append((current, total)),
    )
    decoded = decode_recording(
        packet,
        backend="python",
        progress=lambda current, total: decoded_rows.append((current, total)),
        preview=preview,
    )
    assert decoded.header == encoded.header
    assert encoded.size_bytes == packet.stat().st_size
    assert encoded_rows == decoded_rows == expected_progress
    assert preview_starts == expected_starts
    assert main(["codec", "decode", str(packet), str(exported), "--backend", "python"]) == 0
    np.testing.assert_array_equal(np.load(exported, allow_pickle=False), waveform)


@pytest.mark.parametrize("operation", ["encode", "decode"])
def test_recording_cancellation_keeps_the_previous_destination(
    tmp_path: Path, operation: str
) -> None:
    """Abort actual window processing and retain an existing valid destination."""
    _, waveform, rate = acquisition(None)
    source = tmp_path / "acquisition.npy"
    packet = tmp_path / "recording.sc-codec"
    exported = tmp_path / "export.npy"
    options = RecordingOptions("lossless_stream", frame_rows=257, sample_rate_hz=rate)
    np.save(source, waveform, allow_pickle=False)
    encode_recording(source, packet, options, backend="python")
    decode_recording(packet, exported, backend="python")
    destination = packet if operation == "encode" else exported
    previous = destination.read_bytes()

    def cancel(current: int, total: int) -> None:
        assert current == 257 and total == len(waveform)
        raise InterruptedError("recording cancelled")

    with pytest.raises(InterruptedError, match="recording cancelled"):
        if operation == "encode":
            encode_recording(
                source, packet, options, backend="python", overwrite=True, progress=cancel
            )
        else:
            decode_recording(packet, exported, backend="python", overwrite=True, progress=cancel)
    assert destination.read_bytes() == previous
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        source.name,
        exported.name,
        packet.name,
    ]


def test_sample_window_writer_checks_geometry_and_byte_budget(tmp_path: Path) -> None:
    """Admit precisely fitting windows and preserve an existing file on failure."""
    header = CodecFileHeader("streaming", "lossless", 4, 2, 4, 1000, {})
    target = tmp_path / "recording.sc-codec"
    samples = np.array([[1, 0], [0, 1], [1, 1], [0, 0]], dtype=np.int8)
    initial = encode_recording_windows(target, header, [samples], backend="python")
    original = target.read_bytes()
    accepted = encode_recording_windows(
        target,
        header,
        [samples],
        backend="python",
        overwrite=True,
        max_output_bytes=initial.size_bytes,
    )
    assert accepted == initial
    with pytest.raises(ValueError, match="declared geometry"):
        encode_recording_windows(target, header, [samples[:-1]], overwrite=True)
    with pytest.raises(ValueError, match="configured size limit"):
        encode_recording_windows(
            target,
            header,
            [samples],
            backend="python",
            overwrite=True,
            max_output_bytes=initial.size_bytes - 1,
        )
    assert target.read_bytes() == original


@pytest.mark.parametrize("limit", [0, -1, True, 1.5, "64"])
def test_sample_window_writer_refuses_a_limit_that_is_not_a_positive_integer(
    limit: Any, tmp_path: Path
) -> None:
    """Refuse a byte budget that is not a positive ``int`` before any output exists.

    Parameters
    ----------
    limit : Any
        A zero, negative, boolean, fractional or textual byte budget.
    tmp_path : Path
        Stays empty, because the refusal comes before staging.
    """
    header = CodecFileHeader("streaming", "lossless", 4, 2, 4, 1000, {})
    samples = np.array([[1, 0], [0, 1], [1, 1], [0, 0]], dtype=np.int8)
    with pytest.raises(ValueError, match="recording output limit must be a positive integer"):
        encode_recording_windows(
            tmp_path / "recording.sc-codec",
            header,
            [samples],
            backend="python",
            max_output_bytes=limit,
        )
    assert list(tmp_path.iterdir()) == []


def test_sample_window_writer_checks_the_finished_file_against_its_byte_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Refuse to publish a file that outgrew its budget after the last packet was admitted.

    Each packet reserves its length prefix and the closing digest, so only a writer
    that adds bytes beyond that framing can reach the final check; a writer that
    appends one byte stands in for it.

    Parameters
    ----------
    tmp_path : Path
        Owns the exactly fitting recording and the refused destination.
    monkeypatch : pytest.MonkeyPatch
        Replaces the recording module's file writer with the padding writer.
    """
    header = CodecFileHeader("streaming", "lossless", 4, 2, 4, 1000, {})
    samples = np.array([[1, 0], [0, 1], [1, 1], [0, 0]], dtype=np.int8)
    exact = encode_recording_windows(
        tmp_path / "exact.sc-codec", header, [samples], backend="python"
    )

    def padding_writer(stream: BinaryIO, written: CodecFileHeader, packets: Iterable[bytes]) -> str:
        digest = write_codec_file(stream, written, packets)
        stream.write(b"\0")
        return digest

    monkeypatch.setattr("sc_neurocore.cli.codec.recording.write_codec_file", padding_writer)
    target = tmp_path / "recording.sc-codec"
    with pytest.raises(ValueError, match="encoded recording exceeds its configured size limit"):
        encode_recording_windows(
            target,
            header,
            [samples],
            backend="python",
            max_output_bytes=exact.size_bytes,
        )
    assert sorted(path.name for path in tmp_path.iterdir()) == ["exact.sc-codec"]


def test_recording_rejects_a_hard_link_to_the_source(tmp_path: Path) -> None:
    """Refuse an aliased destination before touching the input acquisition file."""
    source = tmp_path / "source.npy"
    np.save(source, np.ones((4, 2), dtype=np.int8), allow_pickle=False)
    output = tmp_path / "recording.sc-codec"
    output.hardlink_to(source)
    original = source.read_bytes()
    with pytest.raises(ValueError, match="input and output refer to the same file"):
        encode_recording(
            source, output, RecordingOptions("streaming"), backend="python", overwrite=True
        )
    assert source.read_bytes() == original == output.read_bytes()


def test_verification_releases_unretained_frames_between_previews(tmp_path: Path) -> None:
    """Keep an explicit preview alive and release all other decoded buffers."""
    source = tmp_path / "events.npy"
    recording = tmp_path / "events.sc-codec"
    events = np.eye(13, dtype=np.int8)
    np.save(source, events)
    encode_recording(source, recording, RecordingOptions("aer", frame_rows=4), backend="python")
    retained: list[Samples] = []
    previous: list[weakref.ReferenceType[Samples]] = []

    def inspect_window(start: int, fields: Mapping[str, Samples]) -> None:
        """Observe only the owner of each view without prolonging its lifetime."""
        raster = fields["raster"]
        np.testing.assert_array_equal(raster, events[start : start + len(raster)])
        assert not raster.flags.writeable
        if not start:
            retained.append(raster)
        else:
            assert all(reference() is None for reference in previous)
            owner = raster.base
            assert owner is not None
            previous.append(weakref.ref(owner))

    decode_recording(recording, backend="python", preview=inspect_window)
    assert len(previous) == 3
    assert all(reference() is None for reference in previous)
    np.testing.assert_array_equal(retained[0], events[:4])
