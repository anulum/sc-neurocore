# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Recording benchmark packet identities

"""Verify the recorded waveform fixture through the public benchmark command."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from benchmarks.bench_codec_cli import CLI_SOURCES, Comparison, Reference, expected_content
from benchmarks.bench_codec_file_workflows import FILE_SOURCES
from tools.installed_codec_acceptance import codec_source_hashes

from sc_neurocore.cli import main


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
