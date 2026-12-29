# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Codec console integration

"""Exercise the actual console dispatcher on recorded and simulated file inputs."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest

import sc_neurocore
from sc_neurocore.cli import main
from sc_neurocore.cli.codec import samples
from sc_neurocore.spike_codec import list_codec_descriptors, probe_codec
from tools.installed_codec_cases import acquisition
from tools.host_limits import time_limit

_VARIANTS = tuple(
    (description.name, variant.name, description.input_kind)
    for description in list_codec_descriptors()
    for variant in description.variants
)


def test_console_discovery_and_inspection(capsys: pytest.CaptureFixture[str]) -> None:
    """The real parser resolves every installed catalogue variant and inspection."""
    assert main(["codec", "discover"]) == 0
    discovered = json.loads(capsys.readouterr().out)["codecs"]
    assert {item["name"] for item in discovered} == {family for family, _, _ in _VARIANTS}
    assert main(["codec"]) == 0
    assert json.loads(capsys.readouterr().out) == {"codecs": discovered}
    assert main(["codec", "inspect", "predictive", "--variant", "world_model"]) == 0
    probe = json.loads(capsys.readouterr().out)["availability"]
    assert probe["variant"] == "world_model" and "python" in probe["backend_choices"]
    assert main(["codec", "inspect", "nonexistent"]) == 1
    assert "error" in json.loads(capsys.readouterr().err)


def test_discover_probes_match_individual_inspections(capsys: pytest.CaptureFixture[str]) -> None:
    """Require complete, ordered availability including optional and missing components."""
    assert main(["codec", "discover"]) == 0
    static = json.loads(capsys.readouterr().out)
    assert set(static) == {"codecs"}
    assert main(["codec", "discover", "--probe"]) == 0
    combined = json.loads(capsys.readouterr().out)
    checks = combined.pop("availability")
    assert combined == static
    for (codec, variant, _), check in zip(_VARIANTS, checks, strict=True):
        assert (check["name"], check["variant"]) == (codec, variant)
        assert main(["codec", "inspect", codec, "--variant", variant]) == 0
        assert check == json.loads(capsys.readouterr().out)["availability"]


@pytest.mark.parametrize(("codec", "variant", "input_kind"), _VARIANTS)
def test_console_all_public_variants(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    codec: str,
    variant: str,
    input_kind: str,
) -> None:
    """Exercise partial tails, cross-read bytes and export every stated result type."""
    raster, waveform, rate = acquisition(None)
    original = raster if input_kind == "binary_raster" else waveform
    source, packet = tmp_path / "source.npy", tmp_path / "recording.sc-codec"
    decoded = tmp_path / "decoded.npz"
    np.save(source, original, allow_pickle=False)
    selection = [
        "--codec",
        codec,
        "--variant",
        variant,
        "--frame-rows",
        "257",
        "--sample-rate",
        str(rate),
        "--backend",
        "python",
    ]
    assert main(["codec", "encode", str(source), str(packet), *selection]) == 0
    encoded = json.loads(capsys.readouterr().out)
    assert encoded["file"]["variant"] == variant and encoded["backend"] == "python"
    native = "rust" in probe_codec(codec, variant).backend_choices
    decoder = "rust" if native else "python"
    if native:
        second = tmp_path / "native.sc-codec"
        assert main(["codec", "encode", str(source), str(second), *selection[:-1], decoder]) == 0
        assert json.loads(capsys.readouterr().out)["backend"] == "rust"
        assert second.read_bytes() == packet.read_bytes()
    assert main(["codec", "inspect", "--file", str(packet)]) == 0
    assert not json.loads(capsys.readouterr().out)["verified"]
    assert main(["codec", "verify", str(packet), "--backend", decoder]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["verified"] and status["backend"] == decoder
    assert main(["codec", "verify-many", str(packet), str(packet), "--backend", decoder]) == 0
    assert [json.loads(line) for line in capsys.readouterr().out.splitlines()] == [
        {"index": index, "input": str(packet), **status} for index in range(2)
    ]
    assert main(["codec", "decode", str(packet), str(decoded), "--backend", decoder]) == 0
    fields = json.loads(capsys.readouterr().out)["fields"]
    with np.load(decoded, allow_pickle=False) as arrays:
        assert set(arrays.files) == {field["name"] for field in fields}
        for field in fields:
            values = arrays[field["name"]]
            assert values.shape == (field["rows"], field["channels"])
            assert values.dtype == np.dtype(field["dtype"])
        if input_kind == "binary_raster":
            # Timing precision defaults to unity, including on the lossy variant.
            np.testing.assert_array_equal(arrays["raster"], original)
        elif codec == "lossless_stream" or variant.startswith("lossless"):
            np.testing.assert_array_equal(arrays["waveform"], original)


def test_console_matched_benchmark(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Report raw timings and stable packet digests from the same real input."""
    raster, _, _ = acquisition(None)
    source = tmp_path / "raster.npy"
    np.save(source, raster, allow_pickle=False)
    backend = "compare" if "rust" in probe_codec("isi").backend_choices else "python"
    command = ["codec", "benchmark", str(source), "--codec", "isi", "--repetitions", "2"]
    assert main([*command, "--backend", backend]) == 0
    report = json.loads(capsys.readouterr().out)
    runs = report["runs"]
    assert [run["backend"] for run in runs] == (
        ["python", "rust", "rust", "python"] if backend == "compare" else ["python", "python"]
    )
    assert len({run["packet_sha256"] for run in runs}) == 1
    assert len({run["decoded_sha256"] for run in runs}) == 1
    assert all(run["encode_ns"] > 0 and run["decode_ns"] > 0 for run in runs)
    assert main(["codec", "benchmark", str(source), "--codec", "isi", "--repetitions", "0"]) == 1
    assert "repetitions" in json.loads(capsys.readouterr().err)["error"]


@pytest.mark.parametrize(
    ("reshape_data", "reason"),
    [(True, "repetitions disagree"), (False, "input changed during measurement")],
)
def test_benchmark_refuses_input_changes_between_passes(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    reshape_data: bool,
    reason: str,
) -> None:
    """Mutate the real input between real passes and require the benchmark to refuse it."""
    raster, _, _ = acquisition(None)
    source = tmp_path / "raster.npy"
    np.save(source, raster, allow_pickle=False)
    open_samples = samples.open_sample_input
    opened = 0

    @contextmanager
    def change_between_passes(
        path: Path,
        rate: int | None,
        *,
        event_rows: int | None,
        event_channels: int | None,
    ) -> Iterator[samples.SampleInput]:
        nonlocal opened
        opened += 1
        if opened == 2:
            if reshape_data:
                np.save(path, 1 - raster, allow_pickle=False)
            else:
                with path.open("ab") as stream:
                    stream.write(b"additional trailing recording metadata")
        with open_samples(
            path, rate, event_rows=event_rows, event_channels=event_channels
        ) as actual:
            yield actual

    monkeypatch.setattr(samples, "open_sample_input", change_between_passes)
    rc = main(
        [
            "codec",
            "benchmark",
            str(source),
            "--codec",
            "isi",
            "--backend",
            "python",
            "--repetitions",
            "2",
        ]
    )
    assert rc == 1
    status = capsys.readouterr()
    assert not status.out
    assert reason in json.loads(status.err)["error"]


def test_verify_many_recovers_after_failed_inputs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify the entire file and preserve subsequent results after per-file failures."""
    source, good = tmp_path / "raster.npy", tmp_path / "signal with spaces"
    np.save(source, np.eye(9, dtype=np.int8), allow_pickle=False)
    assert (
        main(["codec", "encode", str(source), str(good), "--codec", "aer", "--frame-rows", "2"])
        == 0
    )
    capsys.readouterr()
    damaged = tmp_path / "damaged"
    damaged.write_bytes(good.read_bytes()[:-1])
    paths = [str(p) for p in (good, damaged, tmp_path / "missing", good)]
    assert main(["codec", "verify-many", *paths, "--backend", "python"]) == 1
    streams = capsys.readouterr()
    assert not streams.err
    receipts = [json.loads(line) for line in streams.out.splitlines()]
    assert [row["input"] for row in receipts] == paths
    assert [row["index"] for row in receipts] == list(range(len(paths)))
    assert [row["verified"] for row in receipts] == [True, False, False, True]
    assert receipts[0] == {**receipts[-1], "index": 0}
    assert receipts[1]["error"] and receipts[2]["type"] == "FileNotFoundError"


def test_verify_many_rejects_oversized_batch(capsys: pytest.CaptureFixture[str]) -> None:
    """Refuse the entire oversized request before opening any paths."""
    assert main(["codec", "verify-many", *(["missing"] * 257)]) == 1
    streams = capsys.readouterr()
    assert not streams.out
    assert "at most 256" in json.loads(streams.err)["error"]


def test_verify_many_interrupt_stops_after_completed_receipt(tmp_path: Path) -> None:
    """Interrupt a real second open and never attempt the third request."""
    child = """import signal
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
from sc_neurocore.cli import main

first, second, third = sys.argv[2:]
def interrupt(event, args):
    '''Interrupt the second file in the batch.'''
    if event == "open" and args[0] == second:
        signal.raise_signal(signal.SIGINT)

signal.signal(signal.SIGINT, signal.default_int_handler)
sys.addaudithook(interrupt)
raise SystemExit(main(["codec", "verify-many", first, second, third]))
"""
    package = Path(sc_neurocore.__file__).resolve().parent.parent
    paths = [str(tmp_path / name) for name in ("first", "second", "third")]
    result = subprocess.run(
        [sys.executable, "-B", "-c", child, str(package), *paths],
        capture_output=True,
        text=True,
        timeout=time_limit(600),
        check=False,
    )
    assert result.returncode == 130, result.stderr
    assert json.loads(result.stdout)["input"] == paths[0]
    assert json.loads(result.stderr)["error"] == "codec command interrupted"


def batch_recovery(
    command: list[str], backend: str, first: Path, second: Path
) -> dict[str, object]:
    """Compare mixed-file verification and a repaired retry with fresh single-file reads."""
    original, alternate = first.read_bytes(), second.read_bytes()
    assert original != alternate
    with TemporaryDirectory() as directory:
        work = Path(directory)

        def run(operation: str, inputs: list[str], status: int) -> list[dict[str, object]]:
            """Require an exact exit status and one JSON receipt per path."""
            result = subprocess.run(
                [*command, "codec", operation, *inputs, "--backend", backend],
                cwd=work,
                capture_output=True,
                text=True,
                timeout=time_limit(1800),
                check=False,
            )
            assert result.returncode == status and not result.stderr, result
            lines = result.stdout.splitlines()
            assert len(lines) == len(inputs)
            return [json.loads(line) for line in lines]

        a, b = "first.sc-codec", "second.sc-codec"
        missing, damaged = "missing file", "late error"
        (work / a).write_bytes(original)
        (work / b).write_bytes(alternate)
        (work / damaged).write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
        (left,) = run("verify", [a], 0)
        (right,) = run("verify", [b], 0)
        for single in (left, right):
            assert single["verified"] is True and single["backend"] == backend
        paths = [a, missing, damaged, b, a]
        expected = [
            dict(reference, input=name, index=index)
            for index, (name, reference) in enumerate(
                zip(paths, (left, right, left, right, left), strict=True)
            )
        ]
        initial = run("verify-many", paths, 1)
        assert [initial[i] for i in (0, 3, 4)] == [expected[i] for i in (0, 3, 4)]
        for i, reason in ((1, "FileNotFoundError"), (2, "ValueError")):
            failure = initial[i]
            assert failure["index"] == i and failure["input"] == paths[i]
            assert failure["verified"] is False and failure["type"] == reason
            assert failure["error"]
        assert initial[2]["error"] == "codec file checksum mismatch"
        (work / missing).write_bytes(alternate)
        (work / damaged).write_bytes(original)
        retry = run("verify-many", paths, 0)
        assert retry == expected
    return {
        "backend": backend,
        "source_sha256": [hashlib.sha256(item).hexdigest() for item in (original, alternate)],
        "initial": initial,
        "retry": retry,
    }


def test_mixed_recordings_recover_through_cli(tmp_path: Path) -> None:
    """Recover two different raster formats, preserving the original request order."""
    source = tmp_path / "events.npy"
    np.save(source, np.eye(17, dtype=np.int8))
    first, second = tmp_path / "aer", tmp_path / "isi"
    for path in (first, second):
        assert (
            main(
                [
                    "codec",
                    "encode",
                    str(source),
                    str(path),
                    "--codec",
                    path.name,
                    "--backend",
                    "python",
                ]
            )
            == 0
        )
    entry = "import sys;sys.path.insert(0,sys.argv.pop(1));from sc_neurocore.cli import main;sys.exit(main())"
    command = [
        sys.executable,
        "-I",
        "-B",
        "-c",
        entry,
        str(Path(sc_neurocore.__file__).resolve().parent.parent),
    ]
    report = batch_recovery(command, "python", first, second)
    assert report["source_sha256"] == [
        hashlib.sha256(path.read_bytes()).hexdigest() for path in (first, second)
    ]
