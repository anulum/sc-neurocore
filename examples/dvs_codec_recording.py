# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Polarity-preserving camera occupancy recordings

"""Record a camera crop in millisecond bins or check its saved report and frames."""

from __future__ import annotations

import argparse
from bisect import bisect_left
from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numpy.typing import NDArray

from sc_neurocore.cli.codec.file import CodecFileHeader, read_codec_header
from sc_neurocore.cli.codec.recording import decode_recording, encode_recording_windows
from sc_neurocore.datasets.dvs_projection import DvsProjectionRecording, open_dvs_projection
from sc_neurocore.datasets.dvs_projection_receipt import DvsProjectionLimits

FRAME_ROWS = 127
CROP_BLOCK_EVENTS = 32_768
RATE_HZ = 1000
# Allow JSON escaping of a clock identity from a 1 MiB UTF-8 receipt.
MAX_REPORT_BYTES = 4 << 20
MAX_REPORT_NESTING = 16


@dataclass(frozen=True)
class Window:
    """Select a half-open rectangle and interval relative to the projection origin."""

    left: int
    top: int
    width: int
    height: int
    start: int
    stop: int


def _accumulate(
    block: NDArray[np.float64], window: Window, raster: NDArray[np.int8]
) -> tuple[int, int]:
    """Mark occupied cells in a time-selected block and count events before merging."""
    x, y, polarity, time = block.T
    keep = (
        (x >= window.left)
        & (x < window.left + window.width)
        & (y >= window.top)
        & (y < window.top + window.height)
    )
    times = time[keep]
    bins = np.floor(times).astype(np.int64)
    pixel = (
        (y[keep].astype(np.int64) - window.top) * window.width
        + x[keep].astype(np.int64)
        - window.left
    )
    raster[bins - window.start, 2 * pixel + (polarity[keep] == 1)] = 1
    return len(times), int(np.count_nonzero(times != bins))


def project(
    source: DvsProjectionRecording, window: Window
) -> tuple[NDArray[np.int8], dict[str, object]]:
    """Exhaust the verified projection, retaining both polarities across batch boundaries."""
    receipt = source.receipt
    right = window.left + window.width
    bottom = window.top + window.height
    rows = window.stop - window.start
    channels = 2 * window.width * window.height
    if not (
        0 <= window.left < right <= receipt.width and 0 <= window.top < bottom <= receipt.height
    ):
        raise ValueError("crop must be inside the camera")
    if not (
        0 <= window.start < window.stop <= 2**53
        and rows <= 65535
        and channels <= 4096
        and rows * channels <= 2**23
    ):
        raise ValueError("invalid time window or raster too large")

    raster = np.zeros((rows, channels), dtype=np.int8)
    selected = off_grid = 0
    dense = hashlib.sha256()
    for batch in source.batches():
        dense.update(memoryview(np.ascontiguousarray(batch, dtype="<f8")))
        # The projection reader has already verified nondecreasing timestamps.
        time = batch[:, 3]
        first = bisect_left(time, window.start)
        stop = bisect_left(time, window.stop, lo=first)
        for offset in range(first, stop, CROP_BLOCK_EVENTS):
            end = min(offset + CROP_BLOCK_EVENTS, stop)
            count, fractional = _accumulate(batch[offset:end], window, raster)
            selected += count
            off_grid += fractional
        del time, batch

    occupied = int(np.count_nonzero(raster))
    return raster, {
        "receipt_digest": receipt.digest,
        "dense_digest": "sha256:" + dense.hexdigest(),
        "stream_id": receipt.stream_id,
        "clock_identity": receipt.clock_identity,
        "origin_ticks": str(receipt.origin_ticks),
        "milliseconds_per_tick": str(receipt.milliseconds_per_tick),
        "polarity": receipt.polarity,
        "crop_xywh": [window.left, window.top, window.width, window.height],
        "interval_ms": [window.start, window.stop],
        "sample_rate_hz": RATE_HZ,
        "channels": channels,
        "projected_events": receipt.projected_records,
        "selected_events": selected,
        "off_grid_events": off_grid,
        "merged_events": selected - occupied,
        "occupied_cells": occupied,
        "raster_sha256": hashlib.sha256(memoryview(raster)).hexdigest(),
    }


def check_frames(packet: Path, raster: NDArray[np.int8], decoder: str) -> str:
    """Check the complete header and compare every decoded frame with source occupancy."""
    rows, channels = raster.shape
    expected = CodecFileHeader("streaming", "lossless", rows, channels, FRAME_ROWS, RATE_HZ, {})
    with packet.open("rb") as stream:
        if read_codec_header(stream)[0] != expected:
            raise ValueError("unexpected camera recording header")
        stream.seek(0)
        digest = hashlib.file_digest(stream, "sha256").hexdigest()

    def compare(offset: int, fields: Mapping[str, NDArray[np.generic]]) -> None:
        """Verify a frame at its absolute row offset."""
        frame = fields["raster"]
        if not np.array_equal(frame, raster[offset : offset + len(frame)]):
            raise ValueError(f"camera raster differs at frame starting at row {offset}")

    result = decode_recording(packet, backend=decoder, preview=compare)
    np.testing.assert_equal((result.header, result.backend), (expected, decoder))
    return digest


def _nesting_exceeds(text: str, limit: int) -> bool:
    """Tell whether a JSON text nests brackets deeper than a limit, outside its strings.

    The interpreter's own recursion guard is not a bound: its depth differs
    between Python versions, so the same report would be refused by one and
    parsed by another.
    One pass over the characters keeps the cost linear in the report size,
    also for a string that never closes.
    """
    depth = 0
    in_string = escaped = False
    for char in text:
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char in "[{":
            depth += 1
            if depth > limit:
                return True
        elif char in "]}":
            depth -= 1
    return False


def _saved_report(path: Path, digest: str, window: Window) -> bytes:
    """Read one bounded snapshot and refuse unrelated selections before batch I/O."""
    with path.open("rb") as stream:
        raw = stream.read(MAX_REPORT_BYTES + 1)
    if len(raw) > MAX_REPORT_BYTES:
        raise ValueError("saved camera report exceeds 4 MiB")
    text = raw.decode("utf-8")
    if _nesting_exceeds(text, MAX_REPORT_NESTING):
        raise ValueError("saved camera report nesting is too deep")
    saved = json.loads(text)
    if not isinstance(saved, dict) or saved.get("receipt_digest") != digest:
        raise ValueError("saved camera report differs from the projection receipt")
    for key, expected in (
        ("crop_xywh", [window.left, window.top, window.width, window.height]),
        ("interval_ms", [window.start, window.stop]),
    ):
        values = saved.get(key)
        if (
            not isinstance(values, list)
            or values != expected
            or any(type(item) is not int for item in values)
        ):
            raise ValueError(f"saved camera report differs for {key}")
    return raw


def main() -> None:
    """Publish a verified file or reproduce its original report without replacing it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("projection", type=Path)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--receipt-digest", required=True)
    parser.add_argument(
        "--crop", nargs=4, type=int, required=True, metavar=("X", "Y", "WIDTH", "HEIGHT")
    )
    parser.add_argument("--ms", nargs=2, type=int, required=True, metavar=("START", "STOP"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--encoder", choices=("python", "rust"), default="python")
    mode.add_argument("--verify-report", type=Path)
    parser.add_argument("--decoder", choices=("python", "rust"), default="python")
    args = parser.parse_args()
    try:
        window = Window(*args.crop, *args.ms)
        saved = (
            None
            if args.verify_report is None
            else _saved_report(args.verify_report, args.receipt_digest, window)
        )
        with TemporaryDirectory(dir=args.recording.parent) as directory:
            scratch = Path(directory)
            source = open_dvs_projection(
                args.projection,
                expected_receipt_digest=args.receipt_digest,
                limits=DvsProjectionLimits(1 << 30),
                scratch=scratch,
                backend="numpy",
            )
            raster, report = project(source, window)
            packet = args.recording
            if saved is None:
                packet = scratch / "crop.sc-codec"
                header = CodecFileHeader(
                    "streaming",
                    "lossless",
                    raster.shape[0],
                    raster.shape[1],
                    FRAME_ROWS,
                    RATE_HZ,
                    {},
                )
                raster.setflags(write=False)
                windows = (raster[i : i + FRAME_ROWS] for i in range(0, len(raster), FRAME_ROWS))
                encoded = encode_recording_windows(packet, header, windows, backend=args.encoder)
                np.testing.assert_equal(encoded.backend, args.encoder)
            report["file_sha256"] = check_frames(packet, raster, args.decoder)
            text = json.dumps(report, sort_keys=True)
            if saved is None:
                args.recording.hardlink_to(packet)
            elif saved not in (text.encode(), (text + "\n").encode(), (text + "\r\n").encode()):
                raise ValueError("saved camera report differs")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(text)


if __name__ == "__main__":
    main()
