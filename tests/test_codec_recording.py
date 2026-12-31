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
from typing import Any
import struct
import json
import weakref
import zlib

import numpy as np
import pytest

from sc_neurocore.cli import main
from sc_neurocore.spike_codec import probe_codec
from sc_neurocore.cli.codec.file import (
    CodecFileHeader,
    iter_codec_packets,
    read_codec_header,
    write_codec_file,
)
from sc_neurocore.cli.codec.recording import (
    RecordingOptions,
    decode_recording,
    encode_recording,
    encode_recording_windows,
)
from sc_neurocore.cli.codec.samples import Samples
from tests.studio_linked_installation import changed_installation, run_in_installation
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
    tmp_path: Path,
) -> None:
    """Refuse to publish a file that outgrew its budget after the last packet was admitted.

    Each packet reserves its length prefix and the closing digest, so only a writer
    that adds bytes beyond that framing can reach the final check. The installation of
    this case has a writer that appends one byte.

    Parameters
    ----------
    tmp_path : Path
        Owns the exactly fitting recording, the installation and the refused destination.
    """
    header = CodecFileHeader("streaming", "lossless", 4, 2, 4, 1000, {})
    samples = np.array([[1, 0], [0, 1], [1, 1], [0, 0]], dtype=np.int8)
    recordings = tmp_path / "recordings"
    recordings.mkdir()
    exact = encode_recording_windows(
        recordings / "exact.sc-codec", header, [samples], backend="python"
    )
    fault = """_committed = write_codec_file


def write_codec_file(stream, header, packets):
    digest = _committed(stream, header, packets)
    stream.write(bytes(1))
    return digest
"""
    source = changed_installation(tmp_path / "padding", "cli/codec/file.py", fault)
    script = """
import json, pathlib, sys
import numpy as np
from sc_neurocore.cli.codec.file import CodecFileHeader
from sc_neurocore.cli.codec.recording import encode_recording_windows
header = CodecFileHeader("streaming", "lossless", 4, 2, 4, 1000, {})
samples = np.array([[1, 0], [0, 1], [1, 1], [0, 0]], dtype=np.int8)
try:
    encode_recording_windows(
        pathlib.Path(sys.argv[1]), header, [samples], backend="python", max_output_bytes=int(sys.argv[2])
    )
except ValueError as error:
    print(json.dumps({"refused": str(error)}))
"""
    target = recordings / "recording.sc-codec"
    answer = run_in_installation(source, script, str(target), str(exact.size_bytes))
    assert "encoded recording exceeds its configured size limit" in answer["refused"]
    assert sorted(path.name for path in recordings.iterdir()) == ["exact.sc-codec"]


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


def _damaged_waveform_frames(frame: bytes) -> Iterable[tuple[bytes, str]]:
    """Isolate a CRC error from structural errors with correctly recomputed CRCs."""
    assert frame.startswith(b"WFC2")
    yield frame[:-1] + bytes([frame[-1] ^ 1]), "checksum mismatch"
    body = frame[:-4]
    start = struct.calcsize("!4sIIHHBBBB")
    length = int.from_bytes(body[start : start + 4], "big")
    duplicate = body + body[start : start + 4 + length]
    oversize = body[:start] + b"\xff" * 4 + body[start + 4 :]
    for changed, reason in ((duplicate, "trailing bytes"), (oversize, "truncated")):
        yield changed + struct.pack("!I", zlib.crc32(changed)), reason


_WAVEFORM_BACKENDS = (
    ("python", "rust") if "rust" in probe_codec("waveform", "full").backend_choices else ("python",)
)


@pytest.mark.parametrize("variant", ("full", "waveform", "spike", "lossless", "lossless_rice"))
@pytest.mark.parametrize("writer", _WAVEFORM_BACKENDS)
@pytest.mark.parametrize("backend", _WAVEFORM_BACKENDS)
def test_waveform_export_requires_complete_verification(
    tmp_path: Path, variant: str, writer: str, backend: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """Reject the last damaged frame, late cancellation and a bad file digest before publication."""
    _, samples, rate = acquisition(None)
    source = tmp_path / "source.npy"
    packet = tmp_path / "capture.sc-codec"
    output = tmp_path / "output.npz"
    reference = tmp_path / "reference.npz"
    np.save(source, samples, allow_pickle=False)
    options = RecordingOptions("waveform", variant, frame_rows=257, sample_rate_hz=rate)
    encoded = encode_recording(source, packet, options, backend=writer)
    assert encoded.backend == writer
    original = packet.read_bytes()
    expected = decode_recording(packet, reference, backend="python")
    np.savez(output, previous=samples[:17])
    previous = output.read_bytes()
    observed: list[int] = []

    def progress(current: int, total: int) -> None:
        """Require the previous export to remain visible even after the last row."""
        assert total == len(samples)
        assert output.read_bytes() == previous
        observed.append(current)

    def cancel(current: int, total: int) -> None:
        """Interrupt before the outer digest is read."""
        progress(current, total)
        if current == total:
            raise KeyboardInterrupt

    def retained() -> None:
        """Check the output bytes and the absence of staging directories after unwinding."""
        assert output.read_bytes() == previous
        assert not tuple(tmp_path.glob(".sc-neurocore-codec-*"))

    with packet.open("rb") as stream:
        header, prefix = read_codec_header(stream)
        frames = [frame for _, frame in iter_codec_packets(stream, header, prefix)]
    for damaged, reason in _damaged_waveform_frames(frames[-1]):
        observed.clear()
        # Write a valid outer digest so only the final inner packet is at fault.
        with packet.open("wb") as stream_out:
            write_codec_file(stream_out, header, [*frames[:-1], damaged])
        with pytest.raises(ValueError, match=reason):
            decode_recording(packet, output, backend=backend, overwrite=True, progress=progress)
        assert observed == [257, 514, 771]
        retained()

    observed.clear()
    packet.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    with pytest.raises(ValueError, match="codec file checksum mismatch"):
        decode_recording(packet, output, backend=backend, overwrite=True, progress=progress)
    assert observed == [257, 514, 771, len(samples)]
    retained()

    observed.clear()
    packet.write_bytes(original)
    with pytest.raises(KeyboardInterrupt):
        decode_recording(packet, output, backend=backend, overwrite=True, progress=cancel)
    assert observed == [257, 514, 771, len(samples)]
    retained()

    command = ["codec", "decode", str(packet), str(output), "--backend", backend, "--force"]
    assert main(command) == 0
    assert json.loads(capsys.readouterr().out)["backend"] == backend
    assert packet.read_bytes() == original
    with (
        np.load(reference, allow_pickle=False) as clean,
        np.load(output, allow_pickle=False) as retry,
    ):
        assert retry.files == clean.files == [field.name for field in expected.fields]
        for name in retry.files:
            np.testing.assert_array_equal(retry[name], clean[name], strict=True)
    assert not tuple(tmp_path.glob(".sc-neurocore-codec-*"))
