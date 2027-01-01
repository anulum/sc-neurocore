# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Simulation spike recording metadata

"""Bind an observed simulation timeline to a verified recording file."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from typing import BinaryIO

from sc_neurocore.cli.codec.file import (
    CodecFileHeader,
    iter_codec_packets,
    read_codec_header,
    unique_json_fields,
)
from sc_neurocore.spike_codec import describe_codec

_SCHEMA = "sc-neurocore.simulation-spike-recording.v1"
_MAX_DESCRIPTOR_BYTES = 4096
_FIELDS = frozenset(
    {
        "schema_version",
        "codec_sha256",
        "codec_size_bytes",
        "start_step",
        "stop_step",
        "channels",
        "step_seconds_hex",
        "network_seed",
        "mpi_rank",
    }
)


def integer_sample_rate(step_seconds: float) -> int | None:
    """Return an integral sample rate that reproduces the represented step duration."""
    if not math.isfinite(step_seconds) or step_seconds <= 0:
        raise ValueError("simulation step duration must be finite and positive")
    frequency = 1.0 / step_seconds
    if 1 <= frequency <= (1 << 31) - 1:
        nearest = round(frequency)
        if 1.0 / nearest == step_seconds:
            return nearest
    return None


def _integer(value: object, field: str, minimum: int = 0) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"invalid simulation recording {field}")
    return value


def _seed(value: object) -> int:
    if not isinstance(value, str) or re.fullmatch(r"0|[1-9][0-9]*", value) is None:
        raise ValueError("invalid simulation recording network seed")
    return int(value)


def _step_seconds(value: object) -> float:
    if not isinstance(value, str):
        raise ValueError("invalid simulation recording step duration")
    try:
        duration = float.fromhex(value)
    except (OverflowError, ValueError) as error:
        raise ValueError("invalid simulation recording step duration") from error
    integer_sample_rate(duration)
    if duration.hex() != value:
        raise ValueError("simulation recording step duration must use canonical hex")
    return duration


@dataclass(frozen=True, slots=True)
class SimulationSpikeRecording:
    """Describe a complete simulation capture and its content-addressed codec file.

    The half-open interval uses absolute network step indices. Row zero of
    the codec file corresponds to start_step. step_seconds preserves the
    exact Python float used by the simulation. mpi_rank is zero for a
    distributed aggregate and None for a local capture.
    """

    codec_path: Path
    codec_sha256: str
    codec_size_bytes: int
    start_step: int
    stop_step: int
    channels: int
    step_seconds: float
    network_seed: int
    mpi_rank: int | None

    def descriptor_bytes(self) -> bytes:
        """Write bounded, versioned JSON without nonfinite numbers or machine-local paths."""
        data = json.dumps(
            {
                "schema_version": _SCHEMA,
                "codec_sha256": self.codec_sha256,
                "codec_size_bytes": self.codec_size_bytes,
                "start_step": self.start_step,
                "stop_step": self.stop_step,
                "channels": self.channels,
                "step_seconds_hex": self.step_seconds.hex(),
                "network_seed": str(self.network_seed),
                "mpi_rank": self.mpi_rank,
            },
            separators=(",", ":"),
            sort_keys=True,
            allow_nan=False,
        ).encode("utf-8")
        if len(data) > _MAX_DESCRIPTOR_BYTES:
            raise ValueError("simulation recording descriptor exceeds its size limit")
        return data


def check_lossless_raster_header(header: CodecFileHeader) -> None:
    """Reject incompatible and lossy parameters for an observed simulation."""
    from sc_neurocore.cli.codec.routes import check_file_options

    descriptor = describe_codec(header.codec)
    variant = descriptor.variant(header.variant)
    if (
        descriptor.input_kind != "binary_raster"
        or variant.fidelity == "lossy"
        or header.options.get("timing_precision", 1) != 1
    ):
        raise ValueError("simulation recording requires a lossless raster codec")
    check_file_options(header)


def _verify_codec(stream: BinaryIO, recording: SimulationSpikeRecording) -> None:
    if stream.seek(0, 2) != recording.codec_size_bytes:
        raise ValueError("simulation recording codec size mismatch")
    stream.seek(0)
    digest = hashlib.sha256()
    while chunk := stream.read(1 << 20):
        digest.update(chunk)
    if digest.hexdigest() != recording.codec_sha256:
        raise ValueError("simulation recording codec digest mismatch")
    stream.seek(0)
    header, prefix = read_codec_header(stream)
    check_lossless_raster_header(header)
    if (
        header.rows != recording.stop_step - recording.start_step
        or header.channels != recording.channels
        or header.sample_rate_hz != integer_sample_rate(recording.step_seconds)
    ):
        raise ValueError(
            "simulation recording descriptor disagrees with the codec geometry or clock"
        )
    for _ in iter_codec_packets(stream, header, prefix):
        pass


def verify_simulation_recording(descriptor: Path) -> SimulationSpikeRecording:
    """Verify metadata and complete framing before handing the file to a decoder.

    An ``OSError`` propagates if either the descriptor or the codec file cannot be read.

    Parameters
    ----------
    descriptor : Path
        JSON descriptor placed beside its content-addressed codec file.

    Returns
    -------
    SimulationSpikeRecording
        Verified simulation interval, clock and codec file path.

    Raises
    ------
    ValueError
        The metadata, file length, digest, packet framing or declared
        geometry is invalid or inconsistent.
    """
    with descriptor.open("rb") as stream:
        data = stream.read(_MAX_DESCRIPTOR_BYTES + 1)
    if len(data) > _MAX_DESCRIPTOR_BYTES:
        raise ValueError("simulation recording descriptor exceeds its size limit")
    values: object = json.loads(data, object_pairs_hook=unique_json_fields)
    if (
        not isinstance(values, dict)
        or set(values) != _FIELDS
        or values["schema_version"] != _SCHEMA
    ):
        raise ValueError("unrecognised simulation recording descriptor")
    digest = values["codec_sha256"]
    if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        raise ValueError("invalid simulation recording codec digest")
    start = _integer(values["start_step"], "start step")
    stop = _integer(values["stop_step"], "stop step", start + 1)
    rank = values["mpi_rank"]
    if rank is not None and _integer(rank, "MPI rank") != 0:
        raise ValueError("only the aggregate MPI rank owns a simulation spike capture")
    recording = SimulationSpikeRecording(
        codec_path=descriptor.with_name(f"{digest}.sc-codec"),
        codec_sha256=digest,
        codec_size_bytes=_integer(values["codec_size_bytes"], "codec size", 1),
        start_step=start,
        stop_step=stop,
        channels=_integer(values["channels"], "channels", 1),
        step_seconds=_step_seconds(values["step_seconds_hex"]),
        network_seed=_seed(values["network_seed"]),
        mpi_rank=rank,
    )
    with recording.codec_path.open("rb") as stream:
        _verify_codec(stream, recording)
    return recording
