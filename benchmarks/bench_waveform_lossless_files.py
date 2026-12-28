#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Lossless waveform file baselines

"""Time lossless file encoders and decoders on the same PCM16 WAV inputs."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import shutil
import struct
import sys
import sysconfig
import wave
import zlib
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from hashlib import file_digest, sha256
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from zipfile import ZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from bench_waveform_stream_fixture import read_pcm16
    from waveform_lossless_file_commands import Method, methods, run
finally:
    sys.path.pop(0)

_THREADS = (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "RAYON_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


@dataclass(frozen=True)
class Audio:
    """Source or restored PCM16 samples and their sampling geometry."""

    rows: int
    channels: int
    rate_hz: int
    pcm: bytes


@dataclass(frozen=True)
class Sample:
    """Timed file operations, complete compressed size and verified digests."""

    encode_ns: int
    decode_ns: int
    archive_bytes: int
    archive_sha256: str
    pcm_sha256: str
    wav_bytes_exact: bool | None


def _sha(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _read_wav(path: Path) -> Audio:
    """Read every declared PCM16 frame before comparing source or restored samples."""
    raw, channels, rate = read_pcm16(path)
    return Audio(len(raw) // (2 * channels), channels, rate, raw)


def _prepared_wav(source: Path, audio: Audio, work: Path) -> Path:
    """Give multichannel input a conventional FLAC-compatible PCM header."""
    if audio.channels <= 2:
        return source
    channel_masks = {3: 0x7, 4: 0x33, 5: 0x37, 6: 0x3F, 7: 0x70F, 8: 0x63F}
    if audio.channels not in channel_masks:
        raise ValueError(f"{source.name}: the comparison supports at most eight channels")
    block = 2 * audio.channels
    pcm_subformat = bytes.fromhex("0100000000001000800000aa00389b71")
    fmt = struct.pack(
        "<HHIIHHHHI16s",
        0xFFFE,
        audio.channels,
        audio.rate_hz,
        audio.rate_hz * block,
        block,
        16,
        22,
        16,
        channel_masks[audio.channels],
        pcm_subformat,
    )
    payload = b"WAVEfmt " + struct.pack("<I", len(fmt)) + fmt + b"data"
    header = b"RIFF" + struct.pack("<I", len(payload) + 4 + len(audio.pcm)) + payload
    path = work / "multichannel.wav"
    path.write_bytes(header + struct.pack("<I", len(audio.pcm)) + audio.pcm)
    if _read_wav(path) != audio:
        raise ValueError(f"{source.name}: standard WAV preparation changed the input samples")
    return path


def _sample(
    method: Method,
    tools: dict[str, str],
    source: Path,
    audio: Audio,
    work: Path,
) -> Sample:
    archive = work / f"compressed{method.suffix}"
    restored = work / ("decoded.npy" if method.backend else "decoded.wav")
    paths = {
        "input": str(source),
        "archive": str(archive),
        "decoded": str(restored),
    }
    commands = [
        (tools[step[0]], *(part.format_map(paths) for part in step[1:]))
        for step in (method.encode, method.decode)
    ]
    start = perf_counter_ns()
    encoded = run(commands[0], archive if method.writes_stdout else None)
    encode_ns = perf_counter_ns() - start
    start = perf_counter_ns()
    decoded = run(commands[1], restored if method.writes_stdout else None)
    decode_ns = perf_counter_ns() - start

    wav_exact = None
    if method.backend:
        for report in (encoded, decoded):
            node = json.loads(report)
            if node["backend"] != method.backend or node["file"]["sample_rate_hz"] != audio.rate_hz:
                raise ValueError(f"{method.settings}: backend or sampling rate changed")
        array = np.load(restored, allow_pickle=False)
        if array.shape != (audio.rows, audio.channels) or array.dtype != np.int16:
            raise ValueError(f"{method.settings}: decoded array shape or dtype changed")
        pcm = array.astype("<i2", copy=False).tobytes()
    else:
        wave_data = _read_wav(restored)
        if (wave_data.rows, wave_data.channels, wave_data.rate_hz) != (
            audio.rows,
            audio.channels,
            audio.rate_hz,
        ):
            raise ValueError(f"{method.name}: decoded sampling geometry changed")
        pcm = wave_data.pcm
        wav_exact = _sha(restored) == _sha(source)
    if pcm != audio.pcm:
        raise ValueError(f"{method.name} {method.settings}: decoded samples differ")
    sample = Sample(
        encode_ns,
        decode_ns,
        archive.stat().st_size,
        _sha(archive),
        sha256(pcm).hexdigest(),
        wav_exact,
    )
    archive.unlink()
    restored.unlink()
    return sample


def _compare(
    source: Path,
    methods: tuple[Method, ...],
    tools: dict[str, str],
    repetitions: int,
    work: Path,
) -> dict[str, object]:
    digest = _sha(source)
    audio = _read_wav(source)
    prepared = _prepared_wav(source, audio, work)
    prepared_digest = _sha(prepared)
    timings: list[list[Sample]] = [[] for _ in methods]
    for iteration in range(repetitions + 1):
        offset = iteration % len(methods)
        for place in range(len(methods)):
            index = (place + offset) % len(methods)
            sample = _sample(methods[index], tools, prepared, audio, work)
            if iteration:
                timings[index].append(sample)
    if _sha(source) != digest or _sha(prepared) != prepared_digest:
        raise ValueError(f"{source.name}: input changed during measurement")
    results = []
    codec_digests: dict[str, str] = {}
    for method, samples in zip(methods, timings, strict=True):
        if len({sample.archive_sha256 for sample in samples}) != 1:
            raise ValueError(
                f"{method.name} {method.settings}: compressed bytes changed between runs"
            )
        if method.backend:
            mode, _, _ = method.settings.partition(" / ")
            first = codec_digests.setdefault(mode, samples[0].archive_sha256)
            if first != samples[0].archive_sha256:
                raise ValueError(f"{mode}: Python and Rust framed packets differ")
        results.append(
            {
                "method": asdict(method),
                "results": [asdict(sample) for sample in samples],
                "median_encode_ns": median(sample.encode_ns for sample in samples),
                "median_decode_ns": median(sample.decode_ns for sample in samples),
                "archive_bytes": samples[0].archive_bytes,
                "pcm_ratio": len(audio.pcm) / samples[0].archive_bytes,
            }
        )
    print(f"{source.name}: {len(methods)} methods × {repetitions} verified round trips", flush=True)
    return {
        "input": source.name,
        "wav_sha256": digest,
        "wav_bytes": source.stat().st_size,
        "prepared_wav_sha256": prepared_digest,
        "prepared_wav_bytes": prepared.stat().st_size,
        "pcm_sha256": sha256(audio.pcm).hexdigest(),
        "pcm_bytes": len(audio.pcm),
        "rows": audio.rows,
        "channels": audio.channels,
        "rate_hz": audio.rate_hz,
        "methods": results,
    }


def main() -> None:
    """Write a wheel-bound comparison after verifying every reconstructed sample.

    Each encode and decode uses its normal executable in a separate process.
    The output is created after every input and codec has passed.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", nargs="+", type=Path)
    parser.add_argument("--base-wheel", type=Path, required=True)
    parser.add_argument("--engine-wheel", type=Path, required=True)
    parser.add_argument("--processor", required=True, help="measured CPU model")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repetitions", type=int, default=5)
    args = parser.parse_args()
    checkout = Path(__file__).resolve().parents[1]
    if not sys.flags.isolated or Path.cwd().resolve().is_relative_to(checkout):
        parser.error("run with python -I from outside the checkout")
    if args.repetitions < 1 or args.output.exists() or args.output.is_symlink():
        parser.error("use a positive repetition count and a new output file")

    # Check the entire batch before starting any comparison. Read each source
    # again at use time so the samples and reported digest refer to that run.
    for source in args.wav:
        try:
            _read_wav(source)
        except (OSError, EOFError, ValueError, wave.Error) as exc:
            reason = str(exc).removeprefix(f"{source.name}: ") or "incomplete WAV header"
            parser.error(f"{source}: {reason}")
    if not args.base_wheel.is_file():
        parser.error(f"missing base wheel: {args.base_wheel}")

    sys.path.insert(0, str(checkout / "tools"))
    from installed_codec_acceptance import _installation, _optional_version, _origin

    distribution = importlib.metadata.distribution("sc-neurocore")
    installed = _installation(checkout, args.base_wheel, args.engine_wheel, "native")
    with ZipFile(args.base_wheel) as wheel:
        entry = _origin("sc_neurocore.cli.commands.codec", distribution, wheel, checkout)
    console = Path(sysconfig.get_path("scripts")) / (
        "sc-neurocore.exe" if os.name == "nt" else "sc-neurocore"
    )
    if not console.is_file() or not console.resolve().is_relative_to(Path(sys.prefix).resolve()):
        parser.error("the installed sc-neurocore command is missing")
    tools = {"sc-neurocore": str(console), "python": sys.executable}
    for name in ("flac", "wavpack", "wvunpack", "zstd", "xz"):
        executable = shutil.which(name)
        if executable is None:
            parser.error(f"missing executable: {name}")
        tools[name] = executable
    versions = {
        name: run((tools[name], "--version")).decode().strip()
        for name in ("flac", "wavpack", "wvunpack", "zstd", "xz")
    }
    versions["zlib"] = zlib.ZLIB_RUNTIME_VERSION
    presets = methods()
    with TemporaryDirectory(
        prefix="waveform-files-", dir=args.output.absolute().parent
    ) as directory:
        comparisons = [
            _compare(path.resolve(), presets, tools, args.repetitions, Path(directory))
            for path in args.wav
        ]
    report = {
        "schema": 1,
        "runner_sha256": _sha(Path(__file__)),
        "fixture_sha256": _sha(Path(__file__).with_name("bench_waveform_stream_fixture.py")),
        "commands_sha256": _sha(Path(__file__).with_name("waveform_lossless_file_commands.py")),
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "repetitions": args.repetitions,
        "warmups_per_method": 1,
        "host": {
            "processor": args.processor,
            "platform": platform.platform(),
            "python": sys.version,
            "numerical_dependencies": {
                name: _optional_version(name)
                for name in ("numpy", "scipy", "zstandard", "PyWavelets")
            },
            "logical_cpus": os.cpu_count(),
            "affinity": sorted(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else None,
            "threads": {key: os.environ.get(key) for key in _THREADS},
        },
        "installation": installed,
        "codec_cli_module": entry,
        "tool_versions": versions,
        "executables_sha256": {name: _sha(Path(path)) for name, path in tools.items()},
        "comparisons": comparisons,
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
