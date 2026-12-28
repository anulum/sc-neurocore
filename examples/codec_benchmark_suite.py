#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Spike-raster codec comparison

"""Compare packet sizes and timings on reproducible synthetic spike rasters.

Run python examples/codec_benchmark_suite.py for the density sweep and four
structured or independent rasters. Add --realistic for SpikeInterface unit trains
or --backend both to require Python and Rust to decode each other's packets.
Each reported ratio uses one bit per input cell, including for compressors
that operate on unpacked bytes. No physical recording is used.
"""

from __future__ import annotations

from collections.abc import Sequence
from hashlib import sha256
import lzma
import time
from typing import TYPE_CHECKING
import zlib

import numpy as np

if TYPE_CHECKING or __package__:
    from examples._codec_comparison import measure, parser_for, report
    from examples.codec_benchmark import BenchmarkResult, Raster
    from examples.codec_benchmark_realistic import bench_realistic
else:
    from _codec_comparison import measure, parser_for, report
    from codec_benchmark import BenchmarkResult, Raster
    from codec_benchmark_realistic import bench_realistic


def _pack(spikes: Raster, packed: bool) -> bytes:
    """Store the cells in row order with any final bit padding at the end."""
    return np.packbits(spikes, bitorder="big").tobytes() if packed else spikes.tobytes()


def _unpack(data: bytes, shape: tuple[int, ...], packed: bool) -> Raster:
    """Restore the declared dimensions, discarding only the final padding bits."""
    if packed:
        count = shape[0] * shape[1]
        cells = np.unpackbits(np.frombuffer(data, dtype=np.uint8), count=count, bitorder="big")
        return cells.view(np.int8).reshape(shape)
    return np.frombuffer(data, dtype=np.int8).reshape(shape)


def baseline(spikes: Raster, method: str, *, packed: bool) -> BenchmarkResult:
    """Time a general-purpose compressor including the selected conversion.

    Parameters
    ----------
    spikes : Raster
        Binary samples with the same dimensions as the codec inputs.
    method : str
        Use zlib level nine or XZ with preset six.
    packed : bool
        Pack the bits in row order before compression and unpack after decoding.

    Returns
    -------
    BenchmarkResult
        Complete stream size and warm times. Shape is supplied to the decoder.

    Raises
    ------
    ValueError
        If the method is unknown or the input is not a complete binary int8 grid.
    """
    if method not in ("zlib", "xz"):
        raise ValueError("Expected zlib or xz")
    if spikes.ndim != 2 or not spikes.size or spikes.dtype != np.int8:
        raise ValueError("Expected a nonempty two-dimensional int8 raster")
    if np.ma.is_masked(spikes) or np.any((spikes != 0) & (spikes != 1)):
        raise ValueError("A one-bit baseline requires a fully observed binary raster")

    def encode() -> bytes:
        """Include conversion from the shared raster in the encode time."""
        data = _pack(spikes, packed)
        if method == "zlib":
            return zlib.compress(data, 9)
        return lzma.compress(data, format=lzma.FORMAT_XZ, preset=6)

    def decode(packet: bytes) -> Raster:
        """Return to the same shape and dtype as the codec decoders."""
        data = (
            zlib.decompress(packet)
            if method == "zlib"
            else lzma.decompress(packet, format=lzma.FORMAT_XZ)
        )
        return _unpack(data, spikes.shape, packed)

    reference = encode()
    np.testing.assert_array_equal(decode(reference), spikes, strict=True)
    t0 = time.perf_counter_ns()
    packet = encode()
    t1 = time.perf_counter_ns()
    restored = decode(packet)
    t2 = time.perf_counter_ns()
    np.testing.assert_equal(packet, reference)
    np.testing.assert_array_equal(restored, spikes, strict=True)
    name = "zlib-9" if method == "zlib" else "xz-6"
    return {
        "codec": f"{name}-{'packed' if packed else 'int8'}",
        "backend": "stdlib",
        "ratio": spikes.size / (8 * len(packet)),
        "compress_ms": (t1 - t0) / 1e6,
        "decompress_ms": (t2 - t1) / 1e6,
        "compressed_bytes": len(packet),
        "packet_sha256": sha256(packet).hexdigest(),
        "prediction_accuracy": None,
        "lossless": True,
    }


def bench_density_sweep(backend: str = "auto", json_lines: bool = False) -> None:
    """Compare automatic ISI with two representations for each baseline.

    Parameters
    ----------
    backend : str, default="auto"
        Requested ISI implementation or "both" for a paired comparison.
    json_lines : bool, default=False
        Emit one JSON object for each generation probability.
    """
    rng = np.random.RandomState(42)
    for probability in (0.001, 0.005, 0.01, 0.03, 0.05, 0.1, 0.2, 0.3):
        spikes = (rng.random((2000, 64)) < probability).astype(np.int8)
        results = measure(spikes, backend, isi_only=True)
        for packed in (True, False):
            results.append(baseline(spikes, "zlib", packed=packed))
            results.append(baseline(spikes, "xz", packed=packed))
        report(
            f"Independent cells, p={probability:.1%}, sweep seed 42", spikes, results, json_lines
        )


_DESCRIPTIONS = {
    "sparse": "Independent cells, p=0.1%",
    "bursts-32": "First 32 periodic channels, five spikes every 50 steps",
    "bursts-64": "All 64 periodic channels, five spikes every 50 steps",
    "dense": "Independent cells, p=10%",
}


def _examples() -> dict[str, Raster]:
    """Keep the original generator order and compare the first 32 periodic channels too."""
    rng = np.random.RandomState(42)
    sparse = (rng.random((10000, 256)) < 0.001).astype(np.int8)
    periods = np.zeros((2000, 64), dtype=np.int8)
    for column in range(64):
        for start in range(rng.randint(0, 50), 2000, 50):
            periods[start : start + 5, column] = 1
    dense = (rng.random((1000, 64)) < 0.1).astype(np.int8)
    return {
        "sparse": sparse,
        "bursts-32": periods[:, :32].copy(),
        "bursts-64": periods,
        "dense": dense,
    }


def main(argv: Sequence[str] | None = None) -> None:
    """Run requested workloads and stop on any mismatch or missing dependency.

    Parameters
    ----------
    argv : Sequence[str] | None, default=None
        Options without the program name. Read the command line by default.
    """
    parser = parser_for("Measure lossless spike-raster packets and byte compressors.")
    parser.add_argument(
        "--realistic", action="store_true", help="Also run simulated SpikeInterface unit trains."
    )
    parser.add_argument(
        "--workload",
        choices=("all", "density", *_DESCRIPTIONS),
        default="all",
    )
    args = parser.parse_args(argv)
    try:
        if args.realistic:
            bench_realistic(args.backend, args.json_lines)
        if args.workload in ("all", "density"):
            bench_density_sweep(args.backend, args.json_lines)
        if args.workload != "density":
            for name, raster in _examples().items():
                if args.workload in ("all", name):
                    report(
                        f"{_DESCRIPTIONS[name]}, suite seed 42",
                        raster,
                        measure(raster, args.backend),
                        args.json_lines,
                    )
    except (ValueError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
