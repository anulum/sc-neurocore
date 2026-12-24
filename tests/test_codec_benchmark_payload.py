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
import importlib.util
import json
from pathlib import Path

import pytest
from benchmarks.bench_codec_cli import CLI_SOURCES, Reference, expected_payload
from benchmarks.bench_codec_file_workflows import FILE_SOURCES
from tools.installed_codec_acceptance import codec_source_hashes

from sc_neurocore.cli import main
from sc_neurocore.spike_codec.waveform_compression import section_method


@pytest.mark.parametrize("variant", ["full", "waveform", "spike"])
def test_waveform_packet_reference(variant: str, capsys: pytest.CaptureFixture[str]) -> None:
    """Check the compressor's packet bytes and the original decoded field digest."""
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
    packet = expected_payload(prior)
    decoded = prior["decoded_sha256"]
    if variant == "full" and importlib.util.find_spec("pywt") is not None:
        # The installed reference profile omits wavelet denoising. In a full
        # installation the denoised samples change before either compressor runs.
        decoded = "7b41b35be5401fccfac6860696ab9eb8732ccba23a2e2c1dd3a9626c93e532ef"
        packet = (
            ("bc711847a027c4c076039302ff7cd46fc232b57e01933e6927f424c588c61333", 9599)
            if section_method() == "zlib"
            else ("fe835b342a08aaa9fcc6e20bbf86d3ff72a309e18eb028d051b278b6049c0405", 9894)
        )
    assert (sample["packet_sha256"], sample["payload_bytes"]) == packet
    assert sample["decoded_sha256"] == decoded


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
