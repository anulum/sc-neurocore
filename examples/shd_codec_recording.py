# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Spiking Heidelberg Digits recording conversion

"""Convert an indexed SHD sample or check a saved raster and report against its source."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numpy.typing import NDArray

from sc_neurocore.accel.shd_recordings import read_shd_recording
from sc_neurocore.cli.codec.file import CodecFileHeader, read_codec_header
from sc_neurocore.cli.codec.recording import RecordingOptions, decode_recording, encode_recording
from sc_neurocore.spike_codec import list_codec_descriptors

CHANNELS = 700
RATE_HZ = 1000
MAX_ROWS = 65_535
FRAME_ROWS = 127
MAX_REPORT_BYTES = 64 * 1024


def digest(path: Path) -> str:
    """Hash a file without reading the entire split into memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def rasterize(events: NDArray[np.float64], rows: int) -> tuple[NDArray[np.int8], int]:
    """Bin reader milliseconds from zero and count occurrences shifted off their times."""
    if not 1 <= rows <= MAX_ROWS:
        raise ValueError(f"rows must be between 1 and {MAX_ROWS}")
    units, times = events[:, 0], events[:, 3]
    if not np.all(np.isfinite(times) & (times >= 0) & (times < rows)):
        raise ValueError("every event must lie inside the requested time window")
    if not np.all(
        np.isfinite(units) & (units >= 0) & (units < CHANNELS) & (units == np.floor(units))
    ):
        raise ValueError("SHD unit IDs must be integers from 0 through 699")
    bins = np.floor(times).astype(np.intp)
    raster = np.zeros((rows, CHANNELS), dtype=np.int8)
    raster[bins, units.astype(np.intp)] = 1
    return raster, int(np.count_nonzero(times != bins))


def _project(source: Path, index: int, rows: int) -> tuple[NDArray[np.int8], dict[str, object]]:
    """Read one SHD sample and describe its millisecond projection independently of the codec."""
    events, label = read_shd_recording(source, index, backend="numpy")
    raster, off_grid = rasterize(events, rows)
    occupied = int(np.count_nonzero(raster))
    return raster, {
        "source_sha256": digest(source),
        "index": index,
        "label": label,
        "channels": CHANNELS,
        "rows": rows,
        "sample_rate_hz": RATE_HZ,
        "source_events": len(events),
        "off_grid_events": off_grid,
        "merged_events": len(events) - occupied,
        "occupied_cells": occupied,
        "raster_sha256": hashlib.sha256(raster.tobytes()).hexdigest(),
    }


def convert(
    source: Path,
    index: int,
    rows: int,
    destination: Path,
    *,
    codec: str,
    encoder: str,
    decoder: str,
) -> dict[str, object]:
    """Publish only after decoding every frame and checking the source raster."""
    name, variant = codec.split("/")
    raster, report = _project(source, index, rows)
    options = RecordingOptions(name, variant, frame_rows=FRAME_ROWS, sample_rate_hz=RATE_HZ)
    with TemporaryDirectory(dir=destination.parent) as directory:
        work = Path(directory)
        samples, packet, restored = (
            work / "input.npy",
            work / "recording.sc-codec",
            work / "output.npy",
        )
        np.save(samples, raster, allow_pickle=False)
        encoded = encode_recording(samples, packet, options, backend=encoder)
        decoded = decode_recording(packet, restored, field_name="raster", backend=decoder)
        np.testing.assert_equal((encoded.backend, decoded.backend), (encoder, decoder))
        np.testing.assert_equal(decoded.header, encoded.header)
        np.testing.assert_equal(decoded.header.sample_rate_hz, RATE_HZ)
        np.testing.assert_array_equal(np.load(restored, allow_pickle=False), raster)
        report.update(
            codec=codec,
            encoder=encoded.backend,
            decoder=decoded.backend,
            file_sha256=digest(packet),
        )
        destination.hardlink_to(packet)
    return report


def _variants() -> list[str]:
    """Return the installed raster variants that can preserve every cell."""
    return [
        f"{codec.name}/{variant.name}"
        for codec in list_codec_descriptors()
        if codec.input_kind == "binary_raster"
        for variant in codec.variants
        if variant.fidelity != "lossy"
    ]


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Reject duplicate report fields instead of choosing a value by order."""
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate SHD report field")
    return fields


def _read_report(path: Path, index: int, rows: int) -> dict[str, object]:
    """Reject oversized reports and stale selections before opening either data file."""
    with path.open("rb") as stream:
        data = stream.read(MAX_REPORT_BYTES + 1)
    if len(data) > MAX_REPORT_BYTES:
        raise ValueError(f"SHD report exceeds {MAX_REPORT_BYTES} bytes")
    try:
        report = json.loads(data.decode("utf-8"), object_pairs_hook=_unique_fields)
    except RecursionError as error:
        raise ValueError("SHD report nesting is too deep") from error
    if not isinstance(report, dict):
        raise ValueError("expected an SHD report object")
    for key in ("encoder", "decoder"):
        if report.get(key) not in ("python", "rust"):
            raise ValueError(f"invalid recorded {key}")
    for field, value in (
        ("index", index),
        ("rows", rows),
        ("channels", CHANNELS),
        ("sample_rate_hz", RATE_HZ),
    ):
        if type(report.get(field)) is not int or report[field] != value:
            raise ValueError(f"SHD report mismatch for {field}")
    return dict(report)


def verify_report(
    source: Path, index: int, rows: int, recording: Path, report_path: Path, *, decoder: str
) -> dict[str, object]:
    """Check a saved report, header and every decoded frame without writing any files."""
    report = _read_report(report_path, index, rows)
    codec = report.get("codec")
    if not isinstance(codec, str) or codec not in _variants():
        raise ValueError("expected a lossless SHD raster codec")
    raster, expected = _project(source, index, rows)
    expected.update(
        codec=codec,
        encoder=report["encoder"],
        decoder=report["decoder"],
        file_sha256=digest(recording),
    )
    if report.keys() != expected.keys():
        raise ValueError("unexpected or missing SHD report fields")
    for field, value in expected.items():
        if type(report[field]) is not type(value) or report[field] != value:
            raise ValueError(f"SHD report mismatch for {field}")
    name, variant = codec.split("/")
    header = CodecFileHeader(name, variant, rows, CHANNELS, FRAME_ROWS, RATE_HZ, {})
    with recording.open("rb") as stream:
        if read_codec_header(stream)[0] != header:
            raise ValueError("recording header differs from the SHD report")

    def compare(offset: int, fields: Mapping[str, NDArray[np.generic]]) -> None:
        """Compare the decoded window at the absolute offset supplied by the file reader."""
        window = fields["raster"]
        if not np.array_equal(window, raster[offset : offset + len(window)]):
            raise ValueError(f"SHD raster mismatch in frame at row {offset}")

    decoded = decode_recording(recording, backend=decoder, preview=compare)
    np.testing.assert_equal((decoded.header, decoded.backend), (header, decoder))
    return {"verified": True, "replay_decoder": decoder, "report": expected}


def main() -> None:
    """Write a conversion report or replay an existing source, recording and report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="local SHD HDF5 split")
    parser.add_argument(
        "destination", type=Path, help="new recording file or existing file to verify"
    )
    parser.add_argument("--index", type=int, required=True, help="zero-based recording number")
    parser.add_argument("--rows", type=int, required=True, help="capture duration in milliseconds")
    parser.add_argument("--codec", choices=_variants())
    parser.add_argument("--encoder", choices=("python", "rust"))
    parser.add_argument(
        "--verify-report",
        type=Path,
        metavar="JSON",
        help="check a saved report and recording without writing",
    )
    parser.add_argument("--decoder", choices=("python", "rust"), default="python")
    args = parser.parse_args()
    try:
        if args.verify_report is not None:
            if args.encoder or args.codec:
                parser.error("--encoder and --codec are conversion options")
            report = verify_report(
                args.source,
                args.index,
                args.rows,
                args.destination,
                args.verify_report,
                decoder=args.decoder,
            )
        else:
            report = convert(
                args.source,
                args.index,
                args.rows,
                args.destination,
                codec=args.codec or "aer/lossless",
                encoder=args.encoder or "python",
                decoder=args.decoder,
            )
    except (KeyError, OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
