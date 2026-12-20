# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Recording recovery across installed codecs

"""Check late failures, interruption and clean restart through public recording interfaces."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from sc_neurocore.bci_studio.bci_studio import SpikeCodec
from sc_neurocore.cli import main
from sc_neurocore.cli.codec.file import iter_codec_packets, read_codec_header
from sc_neurocore.cli.codec.recording import RecordingOptions, decode_recording, encode_recording
from sc_neurocore.spike_codec import describe_codec, list_codec_descriptors, probe_codec
from tools.installed_codec_cases import acquisition


def _routes() -> list[tuple[str, str, str, str]]:
    """Pair installed writers and readers for every catalogued mode."""
    routes: list[tuple[str, str, str, str]] = []
    for descriptor in list_codec_descriptors():
        for mode in descriptor.variants:
            choices = probe_codec(descriptor.name, mode.name).backend_choices
            backends = ("python", "rust") if "rust" in choices else ("python",)
            routes.extend((descriptor.name, mode.name, w, b) for w in backends for b in backends)
    return routes


def _preserved(output: Path, original: bytes) -> None:
    """Check the previous result and the absence of unpublished intermediates."""
    assert output.read_bytes() == original
    assert not tuple(output.parent.glob(".sc-neurocore-codec-*"))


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
    options = RecordingOptions(
        codec,
        variant,
        frame_rows=257,
        sample_rate_hz=rate,
        codec_options={"timing_precision": 4} if variant == "lossy" else {},
    )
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
