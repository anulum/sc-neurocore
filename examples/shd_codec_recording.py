# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Spiking Heidelberg Digits recording conversion

"""Convert one indexed SHD sample to a verified, millisecond-resolution raster file."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numpy.typing import NDArray

from sc_neurocore.accel.shd_recordings import read_shd_recording
from sc_neurocore.cli.codec.recording import RecordingOptions, decode_recording, encode_recording
from sc_neurocore.spike_codec import list_codec_descriptors

CHANNELS = 700
RATE_HZ = 1000
MAX_ROWS = 65_535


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
    events, label = read_shd_recording(source, index, backend="numpy")
    raster, off_grid = rasterize(events, rows)
    occupied = int(np.count_nonzero(raster))
    options = RecordingOptions(name, variant, frame_rows=127, sample_rate_hz=RATE_HZ)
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
        report = {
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
            "codec": codec,
            "encoder": encoded.backend,
            "decoder": decoded.backend,
            "raster_sha256": hashlib.sha256(raster.tobytes()).hexdigest(),
            "file_sha256": digest(packet),
        }
        destination.hardlink_to(packet)
    return report


def main() -> None:
    """Select an installed lossless raster variant and print the conversion report."""
    variants = [
        f"{codec.name}/{variant.name}"
        for codec in list_codec_descriptors()
        if codec.input_kind == "binary_raster"
        for variant in codec.variants
        if variant.fidelity != "lossy"
    ]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="local SHD HDF5 split")
    parser.add_argument("destination", type=Path, help="new recording file")
    parser.add_argument("--index", type=int, required=True, help="zero-based recording number")
    parser.add_argument("--rows", type=int, required=True, help="capture duration in milliseconds")
    parser.add_argument("--codec", choices=variants, default="aer/lossless")
    parser.add_argument("--encoder", choices=("python", "rust"), default="python")
    parser.add_argument("--decoder", choices=("python", "rust"), default="python")
    args = parser.parse_args()
    try:
        report = convert(
            args.source,
            args.index,
            args.rows,
            args.destination,
            codec=args.codec,
            encoder=args.encoder,
            decoder=args.decoder,
        )
    except (KeyError, OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
