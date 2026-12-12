# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — SCPN datastream recording exchange

"""Split a canonical SCPN datastream into a framed raster and context, or restore it."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
from numpy.typing import NDArray

from sc_neurocore.cli.codec.file import CodecFileHeader, read_codec_header
from sc_neurocore.cli.codec.recording import decode_recording, encode_recording_windows
from sc_neurocore.network.spike_recording_descriptor import (
    check_lossless_raster_header,
    integer_sample_rate,
)
from sc_neurocore.scpn import SCPNDatastream, write_scpn_datastream
from sc_neurocore.spike_codec import list_codec_descriptors

SCHEMA = "sc-neurocore.scpn.recording.v1"
FRAME_ROWS = 127
MAX_JSON_BYTES = 64 * 1024 * 1024


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Reject duplicate keys at every level of either JSON document."""
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate field in SCPN JSON")
    return result


def _read(path: Path) -> dict[str, Any]:
    """Read one bounded UTF-8 object and preserve numeric types."""
    with path.open("rb") as source:
        data = source.read(MAX_JSON_BYTES + 1)
    if len(data) > MAX_JSON_BYTES:
        raise ValueError("SCPN JSON exceeds 64 MiB")
    value: object = json.loads(data.decode("utf-8"), object_pairs_hook=_unique)
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    return value


def _canonical(value: dict[str, Any]) -> bytes:
    """Give JSON values a stable identity independent of spacing and key order."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _manifest(payload: dict[str, Any], header: CodecFileHeader, digest: str) -> dict[str, Any]:
    """Keep the independent source fields and bind both the raster and complete stream."""
    return {
        "schema_version": SCHEMA,
        "datastream_sha256": hashlib.sha256(_canonical(payload)).hexdigest(),
        "codec_sha256": digest,
        "codec": f"{header.codec}/{header.variant}",
        "context": {
            name: payload[name]
            for name in ("schema_version", "dt_s", "seed", "probabilities", "omega_rad_s", "knm")
        },
    }


def _restore(directory: Path, backend: str) -> SCPNDatastream:
    """Reconstruct the canonical stream only after checking the full paired recording."""
    manifest = _read(directory / "context.json")
    context = manifest["context"]
    if manifest["schema_version"] != SCHEMA or not isinstance(context, dict):
        raise ValueError("invalid SCPN recording context")
    packet = directory / "spikes.sc-codec"
    with packet.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
        if digest != manifest["codec_sha256"]:
            raise ValueError("recording digest mismatch")
        source.seek(0)
        header, _ = read_codec_header(source)
    check_lossless_raster_header(header)
    if (
        not isinstance(context["probabilities"], list)
        or header.rows != len(context["probabilities"])
        or header.channels != 16
        or header.frame_rows != FRAME_ROWS
        or header.sample_rate_hz != integer_sample_rate(context["dt_s"])
    ):
        raise ValueError("recording geometry or clock mismatch")
    spikes: list[list[int]] = []

    def collect(_offset: int, fields: Mapping[str, NDArray[np.generic]]) -> None:
        """Copy each consecutive frame into the JSON rows without retaining its array."""
        spikes.extend(fields["raster"].tolist())

    decoded = decode_recording(packet, backend=backend, preview=collect)
    np.testing.assert_equal((decoded.backend, decoded.header), (backend, header))
    stream = SCPNDatastream.from_json_dict({**context, "spike_train": spikes})
    spikes.clear()
    if _canonical(_manifest(stream.to_json_dict(), header, digest)) != _canonical(manifest):
        raise ValueError("restored datastream does not match the recording context")
    return stream


def pack(source: Path, destination: Path, *, codec: str, backend: str) -> None:
    """Publish both files together after a complete decode and canonical comparison."""
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    payload = _read(source)
    stream = SCPNDatastream.from_json_dict(payload)
    if _canonical(stream.to_json_dict()) != _canonical(payload):
        raise ValueError("expected the complete canonical SCPN datastream")
    name, variant = codec.split("/")
    header = CodecFileHeader(
        name,
        variant,
        stream.n_steps,
        stream.n_layers,
        FRAME_ROWS,
        integer_sample_rate(stream.dt_s),
        {},
    )
    check_lossless_raster_header(header)
    with TemporaryDirectory(dir=destination.parent) as directory:
        scratch = Path(directory)
        staged = scratch / "recording"
        staged.mkdir()
        windows = (
            stream.spike_train[start : start + FRAME_ROWS].astype(np.int8)
            for start in range(0, stream.n_steps, FRAME_ROWS)
        )
        packet = staged / "spikes.sc-codec"
        encoded = encode_recording_windows(packet, header, windows, backend=backend)
        np.testing.assert_equal(encoded.backend, backend)
        with packet.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        manifest = _manifest(payload, header, digest)
        (staged / "context.json").write_bytes(_canonical(manifest))
        del manifest, payload, windows, stream
        _restore(staged, backend)
        staged.rename(destination)


def unpack(source: Path, destination: Path, *, backend: str) -> None:
    """Write a fresh standard datastream from a recording without its original JSON."""
    with TemporaryDirectory(dir=destination.parent) as directory:
        scratch = Path(directory)
        stream = _restore(source, backend)
        result = scratch / "datastream.json"
        write_scpn_datastream(result, stream)
        destination.hardlink_to(result)


def main() -> None:
    """Convert or restore an SCPN recording with an explicitly selected backend."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    writer = commands.add_parser(
        "pack", help="Convert a datastream JSON file into a new directory."
    )
    reader = commands.add_parser(
        "unpack", help="Restore a directory into a new datastream JSON file."
    )
    for command in (writer, reader):
        command.add_argument("source", type=Path)
        command.add_argument("destination", type=Path)
        command.add_argument("--backend", choices=("python", "rust"), default="python")
    variants = [
        f"{codec.name}/{variant.name}"
        for codec in list_codec_descriptors()
        if codec.input_kind == "binary_raster"
        for variant in codec.variants
        if variant.fidelity != "lossy"
    ]
    writer.add_argument("--codec", choices=variants, default="aer/lossless")
    args = parser.parse_args()
    try:
        if args.action == "pack":
            pack(args.source, args.destination, codec=args.codec, backend=args.backend)
        else:
            unpack(args.source, args.destination, backend=args.backend)
    except (KeyError, OSError, TypeError, ValueError, OverflowError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
