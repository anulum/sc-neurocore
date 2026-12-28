#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Reproduce the installed recording codec benchmarks

"""Re-run the installed codec CLI and simulation workloads with their recorded inputs."""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import sysconfig
from collections import Counter
from datetime import UTC, datetime
from hashlib import file_digest
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from typing import NamedTuple, NotRequired, TypedDict, cast
from zipfile import ZipFile


CLI_SOURCES = (
    "benchmarks/bench_codec_cli.py",
    "benchmarks/bench_isi_codec.py",
    "benchmarks/bench_predictive_codec.py",
    "benchmarks/bench_simulation_spike_recording.py",
    "benchmarks/fixtures/codec_cli_pcm16.wav",
    "benchmarks/fixtures/codec_cli_waveform.json",
    "benchmarks/isi_codec_timing.py",
    "src/sc_neurocore/bci_studio/bci_studio.py",
    "src/sc_neurocore/cli/codec/__init__.py",
    "src/sc_neurocore/cli/codec/file.py",
    "src/sc_neurocore/cli/codec/legacy_rle.py",
    "src/sc_neurocore/cli/codec/recording.py",
    "src/sc_neurocore/cli/codec/routes.py",
    "src/sc_neurocore/cli/codec/samples.py",
    "src/sc_neurocore/cli/commands/codec.py",
    "src/sc_neurocore/cli/parser.py",
    "src/sc_neurocore/network/_spike_capture.py",
    "src/sc_neurocore/network/monitor.py",
    "src/sc_neurocore/network/network.py",
    "src/sc_neurocore/network/population.py",
    "src/sc_neurocore/network/spike_recording.py",
    "src/sc_neurocore/network/spike_recording_descriptor.py",
    "src/sc_neurocore/network/stimulus.py",
    "src/sc_neurocore/neurons/equation_builder.py",
)


class Recording(TypedDict):
    """Configuration passed to the recorded CLI benchmark."""

    codec: str
    variant: str
    rows: int
    channels: int
    frame_rows: int
    options: dict[str, object]


class Timing(TypedDict):
    """One installed codec round trip and its packet and output identity."""

    backend: str
    decoder_backend: str
    encode_ns: int
    decode_ns: int
    packet_sha256: str
    decoded_sha256: str
    payload_bytes: int
    file: Recording


class Comparison(TypedDict):
    """Recorded input and raw paired timing rows."""

    recording: str
    input_sha256: str
    runs: list[Timing]
    median_ns: NotRequired[dict[str, dict[str, float]]]


class Reference(TypedDict):
    """Saved file-input comparisons and the seeded simulation benchmark."""

    repetitions: int
    variants: list[Comparison]
    legacy_raster_variants: list[Comparison]
    simulation_spike_recording: dict[str, object]


def _sha(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _run(*argv: str) -> str:
    process = subprocess.run(argv, capture_output=True, text=True, check=False)
    if process.returncode:
        raise RuntimeError(f"{argv[0]} exited with {process.returncode}: {process.stderr.strip()}")
    return process.stdout


def _make_inputs(benchmarks: Path, work: Path) -> None:
    import numpy as np
    from tools.installed_codec_cases import acquisition
    from sc_neurocore.bci_studio.bci_studio import SpikeCodec

    raster, _, _ = acquisition(None)
    np.save(work / "lif-raster.npy", raster, allow_pickle=False)
    (work / "legacy-telemetry.bin").write_bytes(SpikeCodec().encode(raster.reshape(-1)))
    shutil.copyfile(benchmarks / "fixtures/codec_cli_pcm16.wav", work / "synthetic-pcm16.wav")


class PacketReference(NamedTuple):
    """Identities of all framed packets and fields, and the sum of packet lengths."""

    packet_sha256: str
    decoded_sha256: str
    payload_bytes: int


def expected_content(reference: Comparison) -> PacketReference:
    """Select fixed packet and decoded field digests for the recording profile.

    Full-mode channel feedback changes the decoded samples as well as the
    payload. The original report still defines the input and frame boundaries.
    """
    prior = reference["runs"][0]
    settings = prior["file"]
    if settings["codec"] == "waveform" and settings["variant"] in ("full", "waveform"):
        from sc_neurocore.spike_codec.waveform_compression import section_method

        zlib_sections = section_method() == "zlib"
        if settings["variant"] == "full":
            path = Path(__file__).parent / "fixtures" / "codec_cli_waveform.json"
            manifest = json.loads(path.read_bytes())
            if (
                manifest["file"] != settings
                or manifest["input_sha256"] != reference["input_sha256"]
            ):
                raise ValueError(
                    "full-mode reference requires the original PCM16 input and framing"
                )
            filtering = "unfiltered" if importlib.util.find_spec("pywt") is None else "db4"
            profile = manifest["profiles"][filtering]
            payload = profile["zlib" if zlib_sections else "zstandard"]
            return PacketReference(
                payload["packet_sha256"], profile["decoded_sha256"], payload["payload_bytes"]
            )
        if not zlib_sections:
            return PacketReference(
                "6c6f5b5400b474eed484431ef4fb730f5477f0083f433b1e613d55c1f5d2be9c",
                prior["decoded_sha256"],
                792,
            )
    return PacketReference(prior["packet_sha256"], prior["decoded_sha256"], prior["payload_bytes"])


def _compare(
    command: Path, work: Path, reference: Comparison, repetitions: int, legacy: bool
) -> Comparison:
    name = reference["recording"]
    settings = reference["runs"][0]["file"]
    label = f"{name} {settings['codec']}/{settings['variant']}"
    path = work / name
    if _sha(path) != reference["input_sha256"]:
        raise ValueError(f"{label}: benchmark input differs from the reference")
    args = [
        "codec",
        "benchmark",
        str(path),
        "--codec",
        settings["codec"],
        "--variant",
        settings["variant"],
        "--backend",
        "compare",
        "--frame-rows",
        str(settings["frame_rows"]),
        "--repetitions",
        str(repetitions),
    ]
    for option, value in settings["options"].items():
        args.extend(("--option", f"{option}={json.dumps(value)}"))
    if legacy:
        args.extend(
            (
                "--legacy-rle",
                "--rows",
                str(settings["rows"]),
                "--channels",
                str(settings["channels"]),
            )
        )
    row = cast(Comparison, json.loads(_run(str(command), *args)))
    row["recording"] = name
    if row["input_sha256"] != reference["input_sha256"]:
        raise ValueError(f"{label}: the installed command used a different input")
    expected = expected_content(reference)
    runs = row["runs"]
    if Counter(item["backend"] for item in runs) != {"python": repetitions, "rust": repetitions}:
        raise ValueError(f"{label}: missing paired timings")
    for item in runs:
        if item["file"] != settings or item["backend"] != item["decoder_backend"]:
            raise ValueError(f"{label}: different codec settings or backend")
        if min(item["encode_ns"], item["decode_ns"]) <= 0:
            raise ValueError(f"{label}: invalid timing")
        if (item["packet_sha256"], item["decoded_sha256"], item["payload_bytes"]) != expected:
            raise ValueError(f"{label}: packet or decoded output differs from the reference")
    row["median_ns"] = {
        lane: {
            "encode_ns": median(item["encode_ns"] for item in runs if item["backend"] == lane),
            "decode_ns": median(item["decode_ns"] for item in runs if item["backend"] == lane),
        }
        for lane in ("python", "rust")
    }
    print(f"{label}: {len(runs)} parity-checked timings", flush=True)
    return row


def _simulate(
    benchmarks: Path, work: Path, reference: dict[str, object], repetitions: int
) -> dict[str, object]:
    target = work / "simulation.json"
    _run(
        sys.executable,
        "-E",
        "-s",
        "-B",
        str(benchmarks / "bench_simulation_spike_recording.py"),
        "--output",
        str(target),
        "--repetitions",
        str(repetitions),
    )
    current = cast(dict[str, object], json.loads(target.read_bytes()))
    for field in (
        "rows",
        "channels",
        "events",
        "frame_rows",
        "network_seed",
        "stimulus_seed",
        "stimulus_hz",
        "rate_hz",
        "variant",
    ):
        if current[field] != reference[field]:
            raise ValueError(f"simulation: {field} differs from the reference")
    first = cast(list[dict[str, object]], reference["runs"])
    historical = {str(row["backend"]): row for row in first}
    runs = cast(list[dict[str, object]], current["runs"])
    if Counter(row["backend"] for row in runs) != {"python": repetitions, "rust": repetitions}:
        raise ValueError("simulation: missing paired timings")
    for row in runs:
        expected = historical[str(row["backend"])]
        if any(
            row[key] != expected[key] for key in ("codec_sha256", "decoded_sha256", "codec_bytes")
        ):
            raise ValueError("simulation: packet or decoded output differs from the reference")
    print(f"seeded simulation: {len(runs)} parity-checked timings", flush=True)
    return current


def main() -> None:
    """Write a complete comparison using the supplied, already installed release wheels.

    The current interpreter must be isolated and running outside the checkout.
    The output file is created only once the recorded workloads all match.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-wheel", type=Path, required=True)
    parser.add_argument("--engine-wheel", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--processor", required=True, help="measured host CPU model")
    parser.add_argument("--repetitions", type=int, help="paired samples per workload")
    args = parser.parse_args()
    benchmarks = Path(__file__).resolve().parent
    checkout = benchmarks.parent
    if not sys.flags.isolated or Path.cwd().resolve().is_relative_to(checkout):
        parser.error("run with python -I from outside the checkout")
    output = args.output.absolute()
    if output.exists() or output.is_symlink():
        parser.error("choose a new output file")

    # Resolve the runners by the same names as the tests. Keep installed
    # packages first and leave the source package directory off the path.
    sys.path.append(str(checkout))
    from tools.installed_codec_acceptance import (
        _installation,
        _optional_version,
        _origin,
        codec_source_hashes,
    )

    distribution = importlib.metadata.distribution("sc-neurocore")
    installed = _installation(checkout, args.base_wheel, args.engine_wheel, "native")
    with ZipFile(args.base_wheel) as wheel:
        cli_module = _origin("sc_neurocore.cli.commands.codec", distribution, wheel, checkout)
    scripts = Path(sysconfig.get_path("scripts"))
    command = scripts / ("sc-neurocore.exe" if os.name == "nt" else "sc-neurocore")
    if not command.is_file() or not command.resolve().is_relative_to(Path(sys.prefix).resolve()):
        parser.error("the installed sc-neurocore command is missing from this interpreter")

    baseline = benchmarks / "results/codec_cli_backends.json"
    reference = cast(Reference, json.loads(baseline.read_bytes()))
    repetitions = reference["repetitions"] if args.repetitions is None else args.repetitions
    if repetitions <= 0:
        parser.error("repetitions must be positive")
    catalogue = json.loads(_run(str(command), "codec", "discover"))
    discovered = {
        (codec["name"], variant["name"])
        for codec in catalogue["codecs"]
        for variant in codec["variants"]
    }
    planned = {
        (row["runs"][0]["file"]["codec"], row["runs"][0]["file"]["variant"])
        for row in reference["variants"]
    }
    if discovered != planned or len(planned) != len(reference["variants"]):
        raise ValueError("the recorded cases do not cover the installed catalogue")

    with TemporaryDirectory(prefix="codec-cli-", dir=output.parent) as directory:
        work = Path(directory)
        _make_inputs(benchmarks, work)
        variants = [
            _compare(command, work, entry, repetitions, False) for entry in reference["variants"]
        ]
        legacy = [
            _compare(command, work, entry, repetitions, True)
            for entry in reference["legacy_raster_variants"]
        ]
        simulation = _simulate(
            benchmarks, work, reference["simulation_spike_recording"], repetitions
        )

    report = {
        "schema": 1,
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "source_sha256": codec_source_hashes(checkout, CLI_SOURCES),
        "runner_sha256": _sha(Path(__file__)),
        "reference_sha256": _sha(baseline),
        "repetitions": repetitions,
        "host": {
            "processor": args.processor,
            "platform": platform.platform(),
            "python": sys.version,
            "numerical_dependencies": {
                package: _optional_version(package)
                for package in ("numpy", "scipy", "zstandard", "PyWavelets")
            },
            "logical_cpus": os.cpu_count(),
            "affinity": sorted(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else None,
            "load_averages": os.getloadavg() if hasattr(os, "getloadavg") else None,
            "threads": {
                key: os.environ.get(key)
                for key in (
                    "OPENBLAS_NUM_THREADS",
                    "OMP_NUM_THREADS",
                    "RAYON_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS",
                    "BLIS_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS",
                )
            },
        },
        "installation": installed,
        "console_sha256": _sha(command),
        "cli_module": cli_module,
        "variants": variants,
        "legacy_raster_variants": legacy,
        "simulation_spike_recording": simulation,
    }
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
