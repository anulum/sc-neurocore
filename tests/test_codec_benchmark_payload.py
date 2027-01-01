# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Recording benchmark packet identities

"""Verify the recorded waveform fixture through the public benchmark command."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from benchmarks.bench_codec_cli import CLI_SOURCES, Comparison, Reference, expected_content
from benchmarks.bench_codec_file_workflows import FILE_SOURCES, CommandLimits
from tools.installed_codec_acceptance import codec_source_hashes

from sc_neurocore.cli import main


def test_file_workflow_limits_reach_the_measured_commands(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Make each stage reject one byte too few and admit the exact measured size.

    Parameters
    ----------
    tmp_path : Path
        Area for the input, calibration file, measured packet file and export.
    capsys : pytest.CaptureFixture[str]
        Verification receipts and diagnostics from the recording commands.
    """
    values = np.arange(32, dtype=np.int8).reshape(8, 4) % 2
    source, packet, export = tmp_path / "a.npy", tmp_path / "b.sc-codec", tmp_path / "c.npz"
    np.save(source, values, allow_pickle=False)
    encode = ["codec", "encode", str(source), str(packet), "--codec", "aer", "--backend", "python"]
    decode = ["codec", "decode", str(packet), str(export), "--backend", "python"]
    unlimited = CommandLimits()
    assert main([*encode, *unlimited.encode_arguments()]) == 0
    size = packet.stat().st_size
    assert json.loads(capsys.readouterr().out)["bytes"] == size
    assert main([*decode, *unlimited.decode_arguments()]) == 0
    assert json.loads(capsys.readouterr().out)["verified"]
    with np.load(export, allow_pickle=False) as fields:
        np.testing.assert_array_equal(fields["raster"], values)
    packet.unlink()
    export.unlink()

    short = CommandLimits(size - 1, values.nbytes - 1)
    exact = CommandLimits(size, values.nbytes)
    assert main([*encode, *short.encode_arguments()]) == 1
    assert "encoded recording exceeds" in json.loads(capsys.readouterr().err)["error"]
    assert not packet.exists()
    assert main([*encode, *exact.encode_arguments()]) == 0
    assert main([*decode, *short.decode_arguments()]) == 1
    assert "decoded recording needs" in json.loads(capsys.readouterr().err)["error"]
    assert not export.exists()
    assert main([*decode, *exact.decode_arguments()]) == 0
    with np.load(export, allow_pickle=False) as fields:
        np.testing.assert_array_equal(fields["raster"], values)


def test_invalid_file_workflow_limits_fail_before_measurement() -> None:
    """Refuse a nonpositive or boolean byte limit for either command."""
    for limit in (0, -1, True):
        with pytest.raises(ValueError, match="positive integers"):
            CommandLimits(max_output_bytes=limit)
        with pytest.raises(ValueError, match="positive integers"):
            CommandLimits(max_decoded_bytes=limit)


@pytest.mark.parametrize("variant", ["full", "waveform", "spike"])
def test_waveform_packet_reference(variant: str, capsys: pytest.CaptureFixture[str]) -> None:
    """Check the compressor's packet bytes and the corresponding decoded field digest."""
    root = Path(__file__).resolve().parents[1] / "benchmarks"
    baseline: Reference = json.loads((root / "results/codec_cli_backends.json").read_bytes())
    row = next(
        entry
        for entry in baseline["variants"]
        if entry["runs"][0]["file"]["codec"] == "waveform"
        and entry["runs"][0]["file"]["variant"] == variant
    )
    prior = row["runs"][0]
    status = main(
        [
            "codec",
            "benchmark",
            str(root / "fixtures/codec_cli_pcm16.wav"),
            "--codec",
            "waveform",
            "--variant",
            variant,
            "--backend",
            "python",
            "--frame-rows",
            str(prior["file"]["frame_rows"]),
            "--repetitions",
            "1",
        ]
    )
    assert status == 0
    report = json.loads(capsys.readouterr().out)
    assert report["input_sha256"] == row["input_sha256"]
    (sample,) = report["runs"]
    assert sample["file"] == prior["file"]
    expected = expected_content(row)
    assert sample["packet_sha256"] == expected.packet_sha256
    assert sample["payload_bytes"] == expected.payload_bytes
    assert sample["decoded_sha256"] == expected.decoded_sha256
    if variant == "full":
        assert sample["decoded_sha256"] != prior["decoded_sha256"]


def test_full_reference_refuses_other_frame_boundaries(capsys: pytest.CaptureFixture[str]) -> None:
    """The same WAV split at a different sample cannot use the fixed packet reference."""
    source = Path(__file__).resolve().parents[1] / "benchmarks/fixtures/codec_cli_pcm16.wav"
    assert (
        main(
            [
                "codec",
                "benchmark",
                str(source),
                "--codec",
                "waveform",
                "--variant",
                "full",
                "--backend",
                "python",
                "--frame-rows",
                "4095",
                "--repetitions",
                "1",
            ]
        )
        == 0
    )
    observed: Comparison = json.loads(capsys.readouterr().out)
    observed["recording"] = source.name
    assert observed["input_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="original PCM16 input and framing"):
        expected_content(observed)


def test_recording_sources() -> None:
    """Check both platforms against current checkout bytes for each recording runner."""
    root = Path(__file__).resolve().parents[1]
    installed = codec_source_hashes(root)
    console = codec_source_hashes(root, CLI_SOURCES)
    files = codec_source_hashes(root, CLI_SOURCES + FILE_SOURCES)
    assert installed.items() < console.items() < files.items()
    for stem, field, sources in (
        ("installed_codec_backends", "source_hashes", installed),
        ("codec_cli_backends", "source_sha256", console),
        ("codec_file_workflows", "source_sha256", files),
    ):
        for name in (stem, stem.removesuffix("_backends") + "_windows"):
            report = root / "benchmarks" / "results" / f"{name}.json"
            assert json.loads(report.read_bytes())[field].keys() <= sources.keys()
        assert list(sources) == sorted(sources)
    for name, digest in files.items():
        assert name == Path(name).as_posix()
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest


def test_missing_recording_source() -> None:
    """Refuse to publish an incomplete inventory if a runner input disappears."""
    root = Path(__file__).resolve().parents[1]
    with pytest.raises(FileNotFoundError, match="missing-runner"):
        codec_source_hashes(root, ("benchmarks/missing-runner.py",))
