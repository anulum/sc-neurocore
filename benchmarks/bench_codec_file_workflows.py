#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Cold-process codec file workflow benchmark

"""Measure installed encode and decode commands on every recorded file workflow."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import sysconfig
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, cast
from zipfile import ZipFile

if TYPE_CHECKING:
    from benchmarks.bench_codec_cli import Comparison
    from benchmarks.codec_file_workflow import Artifacts

FILE_SOURCES = (
    "benchmarks/bench_codec_file_workflows.py",
    "benchmarks/codec_file_workflow.py",
    "benchmarks/results/codec_cli_backends.json",
)


@dataclass(frozen=True)
class CommandLimits:
    """Apply the same byte limits to both backends of every measured case.

    Attributes
    ----------
    max_output_bytes : int | None, default=None
        Inclusive size of the encoded file, including its framing.
    max_decoded_bytes : int | None, default=None
        Inclusive combined size of the decoded arrays.
    """

    max_output_bytes: int | None = None
    max_decoded_bytes: int | None = None

    def __post_init__(self) -> None:
        """Refuse invalid settings before timing any commands."""
        for limit in (self.max_output_bytes, self.max_decoded_bytes):
            if limit is not None and (type(limit) is not int or limit <= 0):
                raise ValueError("recording byte limits must be positive integers")

    def encode_arguments(self) -> tuple[str, ...]:
        """Return the file size option for each fresh encoder process."""
        if self.max_output_bytes is None:
            return ()
        return "--max-output-bytes", str(self.max_output_bytes)

    def decode_arguments(self) -> tuple[str, ...]:
        """Return the combined field size option for each fresh decoder process."""
        if self.max_decoded_bytes is None:
            return ()
        return "--max-decoded-bytes", str(self.max_decoded_bytes)


def _measure(
    clock: Path | None,
    command: Path,
    work: Path,
    row: Comparison,
    repetitions: int,
    legacy: bool,
    limits: CommandLimits,
) -> dict[str, object]:
    """Time each backend under the same limits and require identical file contents."""
    from benchmarks.bench_codec_cli import _sha
    from benchmarks.codec_file_workflow import (
        artifacts,
        encode_options,
        reference_export_sha,
        timed_command,
    )

    name = row["recording"]
    path = work / name
    prior = row["runs"][0]
    settings = prior["file"]
    if _sha(path) != row["input_sha256"]:
        raise ValueError(f"{name}: input differs from the recorded CLI workload")
    archive, decoded, rss = (work / name for name in ("measured.sc-codec", "measured.npz", "rss"))
    rows: list[dict[str, object]] = []
    stable: Artifacts | None = None
    for repeat in range(repetitions):
        order = ("python", "rust") if repeat % 2 == 0 else ("rust", "python")
        for backend in order:
            encode, saved = timed_command(
                clock,
                rss,
                command,
                "codec",
                "encode",
                str(path),
                str(archive),
                *encode_options(settings, legacy, backend),
                *limits.encode_arguments(),
            )
            decode, verified = timed_command(
                clock,
                rss,
                command,
                "codec",
                "decode",
                str(archive),
                str(decoded),
                "--backend",
                backend,
                *limits.decode_arguments(),
            )
            if (
                saved.get("backend") != backend
                or verified.get("backend") != backend
                or verified.get("verified") is not True
                or saved.get("file") != settings
                or verified.get("file") != settings
            ):
                raise ValueError(
                    f"{settings['codec']}/{settings['variant']}: backend or header drift"
                )
            measured = artifacts(archive, decoded)
            if saved.get("bytes") != measured.framed_bytes:
                raise ValueError("the console disagrees with the measured file size")
            if stable is None:
                expected = reference_export_sha(archive, row)
                if measured.export_sha256 != expected:
                    raise ValueError("the exported arrays differ from the verified packet fields")
                stable = measured
            elif measured != stable:
                raise ValueError("the file artifacts differ across repetitions or backends")
            rows.append(
                {
                    "backend": backend,
                    "repetition": repeat + 1,
                    "encode": encode,
                    "decode": decode,
                    "roundtrip_ns": encode["wall_ns"] + decode["wall_ns"],
                }
            )
            archive.unlink()
            decoded.unlink()
    assert stable is not None
    print(
        f"{name} {settings['codec']}/{settings['variant']}: {len(rows)} verified command pairs",
        flush=True,
    )
    return {
        "recording": name,
        "input_sha256": row["input_sha256"],
        "input_bytes": path.stat().st_size,
        "settings": settings,
        "legacy_rle": legacy,
        "artifacts": asdict(stable),
        "runs": rows,
    }


def main() -> None:
    """Measure every frame-writing command and seal the installed source and input identities."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-wheel", type=Path, required=True)
    parser.add_argument("--engine-wheel", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--processor", required=True)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--max-output-bytes", type=int, help="maximum bytes per encoded file")
    parser.add_argument("--max-decoded-bytes", type=int, help="maximum array bytes per recording")
    parser.add_argument(
        "--time-command", type=Path, default=None if os.name == "nt" else Path("/usr/bin/time")
    )
    args = parser.parse_args()
    try:
        limits = CommandLimits(args.max_output_bytes, args.max_decoded_bytes)
    except ValueError as error:
        parser.error(str(error))
    benchmarks = Path(__file__).resolve().parent
    checkout = benchmarks.parent
    if not sys.flags.isolated or Path.cwd().resolve().is_relative_to(checkout):
        parser.error("run with python -I from outside the checkout")
    if not 5 <= args.repetitions <= 100:
        parser.error("use 5 to 100 independent pairs per workload")
    output = args.output.absolute()
    if output.exists() or output.is_symlink():
        parser.error("choose a new output file")
    sys.path.append(str(checkout))
    from benchmarks.bench_codec_cli import CLI_SOURCES, Reference, _make_inputs, _run, _sha
    from tools.installed_codec_acceptance import (
        _installation,
        _optional_version,
        _origin,
        codec_source_hashes,
    )

    installed = _installation(checkout, args.base_wheel, args.engine_wheel, "native")
    with ZipFile(args.base_wheel) as wheel:
        cli_module = _origin(
            "sc_neurocore.cli.commands.codec",
            importlib.metadata.distribution("sc-neurocore"),
            wheel,
            checkout,
        )
    console = Path(sysconfig.get_path("scripts")) / (
        "sc-neurocore.exe" if os.name == "nt" else "sc-neurocore"
    )
    if not console.is_file() or not console.resolve().is_relative_to(Path(sys.prefix).resolve()):
        parser.error("install the console command in this environment")

    reference_file = benchmarks / "results/codec_cli_backends.json"
    reference = cast(Reference, json.loads(reference_file.read_bytes()))
    catalogue = json.loads(_run(str(console), "codec", "discover"))
    discovered = {
        (codec["name"], variant["name"])
        for codec in catalogue["codecs"]
        for variant in codec["variants"]
    }
    planned = {
        (row["runs"][0]["file"]["codec"], row["runs"][0]["file"]["variant"])
        for row in reference["variants"]
    }
    if (
        discovered != planned
        or len(reference["variants"]) != 18
        or len(reference["legacy_raster_variants"]) != 10
    ):
        raise ValueError("the recorded workloads do not cover the installed file variants")

    started = datetime.now(UTC)
    with TemporaryDirectory(prefix="codec-file-workflows-", dir=output.parent) as directory:
        work = Path(directory)
        _make_inputs(benchmarks, work)
        cases = [
            _measure(args.time_command, console, work, row, args.repetitions, legacy, limits)
            for entries, legacy in (
                (reference["variants"], False),
                (reference["legacy_raster_variants"], True),
            )
            for row in entries
        ]
    report = {
        "schema": 1,
        "started_utc": started.isoformat(),
        "finished_utc": datetime.now(UTC).isoformat(),
        "scope": "fresh console process per stage, normal filesystem cache, atomic file publication",
        "repetitions": args.repetitions,
        "limits": asdict(limits),
        "host": {
            "processor": args.processor,
            "platform": platform.platform(),
            "python": sys.version,
            "affinity": sorted(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else None,
            "threads": {
                key: os.environ.get(key)
                for key in (
                    "OPENBLAS_NUM_THREADS",
                    "OMP_NUM_THREADS",
                    "RAYON_NUM_THREADS",
                    "MKL_NUM_THREADS",
                )
            },
            "dependencies": {
                package: _optional_version(package)
                for package in ("numpy", "scipy", "zstandard", "PyWavelets")
            },
        },
        "source_sha256": codec_source_hashes(checkout, CLI_SOURCES + FILE_SOURCES),
        "installation": installed,
        "console_sha256": _sha(console),
        "cli_module": cli_module,
        "time_command_sha256": _sha(args.time_command) if args.time_command else None,
        "time_command_version": subprocess.check_output(
            [args.time_command, "--version"], text=True
        ).splitlines()[0]
        if args.time_command
        else None,
        "cases": cases,
    }
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
