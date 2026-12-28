# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Recording recovery across installed codecs

"""Check late failures, interruption and clean restart through public recording interfaces."""

from __future__ import annotations

import errno
import json
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from typing import TypeVar

import numpy as np
import pytest

from sc_neurocore.bci_studio.bci_studio import SpikeCodec
from sc_neurocore.cli import main
from sc_neurocore.cli.codec.file import iter_codec_packets, read_codec_header
from sc_neurocore.cli.codec.recording import (
    Progress,
    RecordingOptions,
    decode_recording,
    encode_recording,
)
from sc_neurocore.spike_codec import describe_codec, list_codec_descriptors, probe_codec
from tools.installed_codec_cases import acquisition

_FRAME_ROWS = 257
_Result = TypeVar("_Result")


def _routes() -> list[tuple[str, str, str, str]]:
    """Pair installed writers and readers for every catalogued mode."""
    routes: list[tuple[str, str, str, str]] = []
    for descriptor in list_codec_descriptors():
        for mode in descriptor.variants:
            choices = probe_codec(descriptor.name, mode.name).backend_choices
            backends = ("python", "rust") if "rust" in choices else ("python",)
            routes.extend((descriptor.name, mode.name, w, b) for w in backends for b in backends)
    return routes


def _recording_options(codec: str, variant: str, rate: int) -> RecordingOptions:
    """Use the same packet boundaries and precision on every retry."""
    return RecordingOptions(
        codec,
        variant,
        frame_rows=_FRAME_ROWS,
        sample_rate_hz=rate,
        codec_options={"timing_precision": 4} if variant == "lossy" else {},
    )


def _preserved(output: Path, original: bytes) -> None:
    """Check the previous result and the absence of unpublished intermediates."""
    assert output.read_bytes() == original
    assert not tuple(output.parent.glob(".sc-neurocore-codec-*"))


def _retry_publication(destination: Path, write: Callable[[], _Result]) -> _Result:
    """Refuse a replacement on the filesystem, then retry the same public call."""
    if destination.exists():
        previous = destination.read_bytes()
        if sys.platform == "win32":
            # A reader without delete sharing prevents replacement until close.
            with destination.open("rb"), pytest.raises(PermissionError) as locked:
                write()
            assert locked.value.filename2 == str(destination)
        else:
            from tests.resource_limits_support import file_size_limit

            # Even the earlier, shorter recording would not fit.
            with file_size_limit(len(previous) - 1), pytest.raises(OSError) as full:
                write()
            assert full.value.errno == errno.EFBIG
        _preserved(destination, previous)
    return write()


@contextmanager
def _interrupt_last_window(destination: Path, rows: int) -> Iterator[Progress]:
    """Check what another reader sees at the last callback and after cancellation."""
    observed: list[int] = []

    def published() -> bytes | None:
        """Read the visible destination without consulting the staged output."""
        return destination.read_bytes() if destination.exists() else None

    previous = published()

    def interrupt(done: int, total: int) -> None:
        """Interrupt after every input row has been processed."""
        assert total == rows
        observed.append(done)
        if done == total:
            assert published() == previous
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        yield interrupt
    assert observed == [*range(_FRAME_ROWS, rows, _FRAME_ROWS), rows]
    assert published() == previous
    assert not tuple(destination.parent.glob(".sc-neurocore-codec-*"))


@pytest.mark.parametrize(("codec", "variant", "writer", "reader"), _routes())
def test_last_progress_precedes_publication(
    tmp_path: Path, codec: str, variant: str, writer: str, reader: str
) -> None:
    """Retry after cancellation and a failed replacement for packets, NPZ and every NPY field."""
    raster, samples, rate = acquisition(None)
    values = raster if describe_codec(codec).input_kind == "binary_raster" else samples
    source = tmp_path / "source.npy"
    packet = tmp_path / "recording.sc-codec"
    archive = tmp_path / "export.npz"
    reference = tmp_path / "reference.npz"
    options = _recording_options(codec, variant, rate)
    for rows in (2 * _FRAME_ROWS, len(values)):
        replace = rows == len(values)
        np.save(source, values[:rows], allow_pickle=False)
        encode = partial(
            encode_recording, source, packet, options, backend=writer, overwrite=replace
        )
        with _interrupt_last_window(packet, rows) as stop:
            encode(progress=stop)
        written = _retry_publication(packet, encode)
        assert written.header.rows == rows and written.backend == writer
        decode_recording(packet, reference, backend="python", overwrite=replace)
        export = partial(decode_recording, packet, archive, backend=reader, overwrite=replace)
        with _interrupt_last_window(archive, rows) as stop:
            export(progress=stop)
        assert _retry_publication(archive, export).backend == reader
        with (
            np.load(reference, allow_pickle=False) as expected,
            np.load(archive, allow_pickle=False) as actual,
        ):
            assert actual.files == expected.files and actual.files
            for field in expected.files:
                array = tmp_path / f"{field}.npy"
                extract = partial(
                    decode_recording,
                    packet,
                    array,
                    backend=reader,
                    field_name=field,
                    overwrite=replace,
                )
                with _interrupt_last_window(array, rows) as stop:
                    extract(progress=stop)
                assert _retry_publication(array, extract).backend == reader
                np.testing.assert_array_equal(actual[field], expected[field], strict=True)
                np.testing.assert_array_equal(
                    np.load(array, allow_pickle=False), expected[field], strict=True
                )


@pytest.mark.parametrize(("codec", "variant", "writer", "reader"), _routes())
def test_restart_after_late_file_failure(
    tmp_path: Path,
    codec: str,
    variant: str,
    writer: str,
    reader: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Reject damaged tails and cancelled writes before retrying a multi-frame export."""
    raster, samples, rate = acquisition(None)
    binary = describe_codec(codec).input_kind == "binary_raster"
    source = tmp_path / "source.npy"
    np.save(source, raster if binary else samples, allow_pickle=False)
    packet = tmp_path / "recording"
    reference = tmp_path / "reference.npz"
    output = tmp_path / "result.npz"
    options = _recording_options(codec, variant, rate)
    assert encode_recording(source, packet, options, backend=writer).backend == writer
    original = packet.read_bytes()
    expected = decode_recording(packet, reference, backend="python")
    with packet.open("rb") as stream:
        header, prefix = read_codec_header(stream)
        frames = list(iter_codec_packets(stream, header, prefix))
    assert [rows for rows, _ in frames] == [257, 257, 257, 256]
    boundary = len(original) - 32 - len(frames[-1][1]) - 4
    assert original[boundary + 4 : -32] == frames[-1][1]
    np.savez(output, previous=raster)
    previous = output.read_bytes()
    progress: list[int] = []

    def observe(rows: int, total: int) -> None:
        """Record successful windows before a refusal."""
        assert total == len(samples)
        progress.append(rows)

    def interrupt(rows: int, total: int) -> None:
        """Cancel after the second completed frame."""
        observe(rows, total)
        if rows == 514:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        encode_recording(
            source, packet, options, backend=writer, overwrite=True, progress=interrupt
        )
    assert progress == [257, 514]
    _preserved(packet, original)
    progress.clear()
    with pytest.raises(KeyboardInterrupt):
        decode_recording(packet, output, backend=reader, overwrite=True, progress=interrupt)
    assert progress == [257, 514]
    _preserved(output, previous)
    damaged = tmp_path / "damaged"
    early = [257, 514, 771]
    late = [*early, 1027]
    for payload, reason, seen in (
        (original[:boundary], "truncated codec file", early),
        (
            original[:boundary] + b"\xff" * 4 + original[boundary + 4 :],
            "invalid codec file packet size",
            early,
        ),
        (original[:-33], "truncated codec file", early),
        (original[:-1], "truncated codec file", late),
        (original[:-1] + bytes([original[-1] ^ 1]), "codec file checksum mismatch", late),
        (original + b"x", "trailing bytes", late),
    ):
        damaged.write_bytes(payload)
        progress.clear()
        with pytest.raises(ValueError, match=reason):
            decode_recording(damaged, output, backend=reader, overwrite=True, progress=observe)
        assert progress == seen
        _preserved(output, previous)

    progress.clear()
    with pytest.raises(ValueError, match="exceeds its configured size limit"):
        encode_recording(
            source,
            packet,
            options,
            backend=writer,
            overwrite=True,
            progress=observe,
            max_output_bytes=len(original) - 1,
        )
    assert progress == early
    _preserved(packet, original)
    retried = encode_recording(
        source, packet, options, backend=writer, overwrite=True, max_output_bytes=len(original)
    )
    assert retried.backend == writer
    assert packet.read_bytes() == original
    assert main(["codec", "decode", str(packet), str(output), "--backend", reader, "--force"]) == 0
    assert json.loads(capsys.readouterr().out)["backend"] == reader
    with (
        np.load(reference, allow_pickle=False) as clean,
        np.load(output, allow_pickle=False) as retry,
    ):
        assert retry.files == clean.files == [field.name for field in expected.fields]
        for name in retry.files:
            np.testing.assert_array_equal(retry[name], clean[name], strict=True)
    assert not tuple(tmp_path.glob(".sc-neurocore-codec-*"))


@pytest.mark.parametrize(
    "writer", ["python", "rust"] if "rust" in probe_codec("aer").backend_choices else ["python"]
)
def test_restart_legacy_import(tmp_path: Path, writer: str) -> None:
    """Reject an incomplete run and extra bytes even after several successful windows."""
    raster, _, rate = acquisition(None)
    raster[:301] = 0
    raster[-2] = 0
    raster[-1] = 1
    source = tmp_path / "legacy.bin"
    original = SpikeCodec().encode(raster.reshape(-1))
    assert original[-2:] == b"\x01\x03"
    packet = tmp_path / "recording"
    output = tmp_path / "raster.npy"
    options = RecordingOptions(
        "aer",
        "lossless",
        frame_rows=257,
        sample_rate_hz=rate,
        rows=len(raster),
        channels=raster.shape[1],
        legacy_rle=True,
    )
    source.write_bytes(original)
    encode_recording(source, packet, options, backend=writer)
    prior = packet.read_bytes()
    seen: list[int] = []
    early = [257, 514, 771]
    for payload, reason, progress in (
        (original[:-1], "truncated legacy RLE run", early),
        (original[:-1] + b"\x04", "invalid legacy RLE run", early),
        (original + b"\x00\x01", "runs do not match", [*early, len(raster)]),
    ):
        source.write_bytes(payload)
        seen.clear()
        with pytest.raises(ValueError, match=reason):
            encode_recording(
                source,
                packet,
                options,
                backend=writer,
                overwrite=True,
                progress=lambda rows, total: seen.append(rows),
            )
        assert seen == progress
        _preserved(packet, prior)
    source.write_bytes(original)
    assert (
        encode_recording(source, packet, options, backend=writer, overwrite=True).backend == writer
    )
    assert packet.read_bytes() == prior
    decode_recording(packet, output, backend="python")
    np.testing.assert_array_equal(np.load(output, allow_pickle=False), raster, strict=True)
