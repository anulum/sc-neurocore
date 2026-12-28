# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Measurement and validation for installed codec file commands

"""Measure full console processes and verify their saved packet and array identities."""

from __future__ import annotations

import hashlib
import json
import struct
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns
from typing import Any, TypedDict, cast

import numpy as np
from benchmarks.bench_codec_cli import Comparison, Recording, _sha, expected_content
from numpy.typing import NDArray

from sc_neurocore.cli.codec.file import iter_codec_packets, read_codec_header
from sc_neurocore.cli.codec.recording import decode_recording


class Stage(TypedDict):
    """Wall time and resident memory for one fresh command process."""

    wall_ns: int
    peak_rss_kib: int | None


@dataclass(frozen=True)
class Artifacts:
    """File sizes and packet/export content fingerprints."""

    framed_sha256: str
    framed_bytes: int
    export_sha256: str
    export_bytes: int


def encode_options(settings: Recording, legacy: bool, backend: str) -> list[str]:
    """Select the settings of the historical encoding command."""
    args = [
        "--codec",
        settings["codec"],
        "--variant",
        settings["variant"],
        "--backend",
        backend,
        "--frame-rows",
        str(settings["frame_rows"]),
    ]
    for key, value in settings["options"].items():
        args.extend(("--option", f"{key}={json.dumps(value)}"))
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
    return args


def timed_command(
    clock: Path | None, sample: Path, command: Path, *args: str
) -> tuple[Stage, dict[str, object]]:
    """Time a fresh CLI process, collecting peak RSS when GNU time is available."""
    prefix = [] if clock is None else [str(clock), "-f", "%M", "-o", str(sample)]
    start = perf_counter_ns()
    process = subprocess.run(
        [*prefix, str(command), *args],
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    elapsed = perf_counter_ns() - start
    if process.returncode:
        raise RuntimeError(f"{args[:2]} exited {process.returncode}: {process.stderr.strip()}")
    peak = None
    if clock is not None:
        peak = int(sample.read_text().strip())
        if peak <= 0:
            raise ValueError("GNU time did not record peak resident memory")
        sample.unlink()
    return {"wall_ns": elapsed, "peak_rss_kib": peak}, cast(
        dict[str, object], json.loads(process.stdout)
    )


def _field_hash(fields: Mapping[str, NDArray[Any]]) -> str:
    """Fingerprint complete arrays with their names, shapes and element types."""
    digest = hashlib.sha256()
    for name, values in sorted(fields.items()):
        metadata = json.dumps((name, values.dtype.str, values.shape), separators=(",", ":"))
        digest.update(metadata.encode("ascii") + b"\n")
        digest.update(values.tobytes())
    return digest.hexdigest()


def reference_export_sha(archive: Path, reference: Comparison) -> str:
    """Check the compressor-specific framed payload and verify every decoded field."""
    expected = expected_content(reference)
    payload, output = hashlib.sha256(), hashlib.sha256()
    count = 0
    with archive.open("rb") as stream:
        header, prefix = read_codec_header(stream)
        for _, packet in iter_codec_packets(stream, header, prefix):
            payload.update(struct.pack("!I", len(packet)))
            payload.update(packet)
            count += len(packet)
    if (payload.hexdigest(), count) != (expected.packet_sha256, expected.payload_bytes):
        raise ValueError("the encoded file does not preserve the reference payload")

    columns: dict[str, list[NDArray[Any]]] = {}

    def preview(_offset: int, fields: Mapping[str, NDArray[Any]]) -> None:
        """Collect verified arrays and update the per-frame digest."""
        for name, values in sorted(fields.items()):
            output.update(name.encode("ascii"))
            output.update(values.tobytes())
            columns.setdefault(name, []).append(values)

    decode_recording(archive, backend="rust", preview=preview)
    if output.hexdigest() != expected.decoded_sha256:
        raise ValueError("the encoded file did not decode to the reference fields")
    return _field_hash({name: np.concatenate(chunks) for name, chunks in columns.items()})


def artifacts(archive: Path, decoded: Path) -> Artifacts:
    """Read the measured outputs with numeric arrays and stable content identities."""
    with np.load(decoded, allow_pickle=False) as output:
        digest = _field_hash({name: output[name] for name in output.files})
    return Artifacts(_sha(archive), archive.stat().st_size, digest, decoded.stat().st_size)
