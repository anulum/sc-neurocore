# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Verified comparisons for binary spike rasters

"""Measure complete lossless packets on one fixed binary raster at a time."""

from __future__ import annotations

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import inf
import platform
from typing import TYPE_CHECKING

import numpy as np

from sc_neurocore.spike_codec import (
    AERSpikeCodec,
    DeltaSpikeCodec,
    PredictiveSpikeCodec,
    SpikeCodec,
    StreamingSpikeCodec,
)

if TYPE_CHECKING or __package__:
    from examples.codec_benchmark import (
        BenchmarkResult,
        Raster,
        RasterCodec,
        benchmark_codec,
        verify_pair,
    )
else:
    from codec_benchmark import BenchmarkResult, Raster, RasterCodec, benchmark_codec, verify_pair


def parser_for(description: str) -> ArgumentParser:
    """Build the common engine and output switches for both command lines.

    Parameters
    ----------
    description : str
        Summary of the cases that the command can run.

    Returns
    -------
    ArgumentParser
        Parser with explicit backend selection and optional machine-readable output.
    """
    parser = ArgumentParser(description=description)
    parser.add_argument(
        "--backend",
        choices=("auto", "python", "rust", "both"),
        default="auto",
        help="Use both for byte comparisons and cross-decoding before timing.",
    )
    parser.add_argument(
        "--json-lines", action="store_true", help="Write one JSON object per verified raster."
    )
    return parser


def _variants(backend: str) -> dict[str, RasterCodec]:
    """Create fresh encoders so each run starts with the same predictor state."""
    return {
        "isi-varint": SpikeCodec(entropy="varint", backend=backend),
        "isi-huffman": SpikeCodec(entropy="huffman", backend=backend),
        "isi-auto": SpikeCodec(entropy="auto", backend=backend),
        "predictive-ema": PredictiveSpikeCodec(predictor="ema", alpha=0.005, backend=backend),
        "predictive-lfsr": PredictiveSpikeCodec(predictor="lfsr", alpha_q8=1, backend=backend),
        "predictive-ctx": PredictiveSpikeCodec(
            predictor="context", context_bits=8, backend=backend
        ),
        "predictive-world": PredictiveSpikeCodec(predictor="world_model", backend=backend),
        "delta-g4": DeltaSpikeCodec(group_size=4, backend=backend),
        "delta-g8": DeltaSpikeCodec(group_size=8, backend=backend),
        "streaming-20": StreamingSpikeCodec(window_size=20, backend=backend),
        "aer": AERSpikeCodec(backend=backend),
    }


def measure(spikes: Raster, backend: str, *, isi_only: bool = False) -> list[BenchmarkResult]:
    """Verify lossless reconstruction before reporting warm encode and decode times.

    Parameters
    ----------
    spikes : Raster
        Time-by-unit int8 input counted at one bit per cell.
    backend : str
        A codec backend or "both" to require identical Python and Rust packets.
    isi_only : bool, default=False
        Limit a density comparison to automatic ISI coding.

    Returns
    -------
    list[BenchmarkResult]
        A row for each measured implementation of each requested configuration.
    """
    routes = ("python", "rust") if backend == "both" else (backend,)
    groups = [
        {"isi-auto": SpikeCodec(entropy="auto", backend=route)} if isi_only else _variants(route)
        for route in routes
    ]
    results: list[BenchmarkResult] = []
    for name in groups[0]:
        codecs = [group[name] for group in groups]
        reference = verify_pair(codecs[0], codecs[1], spikes) if backend == "both" else None
        results.extend(benchmark_codec(c, spikes, name, reference=reference) for c in codecs)
    return results


def report(title: str, spikes: Raster, results: list[BenchmarkResult], json_lines: bool) -> None:
    """Show packet costs and whole-raster times, keeping predictor accuracy separate.

    Parameters
    ----------
    title : str
        Workload parameters and source, including any sampling clock.
    spikes : Raster
        The input against which every reconstruction was checked.
    results : list[BenchmarkResult]
        Warm measurements after verification and any paired checks.
    json_lines : bool
        Include the source and packet hashes and unrounded values in a JSON record.

    Raises
    ------
    ValueError
        If there is no result, a mode is lossy or a duration cannot be measured.
    """
    if not results or not all(row["lossless"] for row in results):
        raise ValueError("Report requires verified lossless packets")
    if any(
        not (0 < row["compress_ms"] < inf and 0 < row["decompress_ms"] < inf) for row in results
    ):
        raise ValueError("Expected a finite positive clock interval")
    rows, columns = spikes.shape
    count = int(spikes.sum())
    environment = f"{platform.system()} {platform.machine()}, Python {platform.python_version()}, NumPy {np.__version__}"
    ordered = sorted(results, key=lambda item: item["compressed_bytes"])
    if json_lines:
        print(
            json.dumps(
                {
                    "scenario": title,
                    "environment": environment,
                    "shape": spikes.shape,
                    "spikes": count,
                    "input_bits": spikes.size,
                    "int8_sha256": sha256(spikes.tobytes()).hexdigest(),
                    "results": ordered,
                },
                allow_nan=False,
            ),
            flush=True,
        )
        return
    print(f"\n{title} ({environment})")
    print(f"{rows:,} x {columns}, {count:,} spikes ({count / spikes.size:.4%} occupancy)")
    print("One bit per cell. One warm call per direction after exact reconstruction.")
    print(
        f"{'Codec':<18} {'Backend':<8} {'Bytes':>9} {'Ratio':>9} "
        f"{'Enc (ms)':>10} {'Dec (ms)':>10} {'Enc (Mbit/s)':>13} {'Accuracy':>9}"
    )
    for row in ordered:
        accuracy = row["prediction_accuracy"]
        score = "-" if accuracy is None else f"{accuracy:.3%}"
        rate = spikes.size / (1000 * row["compress_ms"])
        print(
            f"{row['codec']:<18} {row['backend']:<8} {row['compressed_bytes']:>9,} "
            f"{row['ratio']:>8.3f}x {row['compress_ms']:>10.3f} {row['decompress_ms']:>10.3f} "
            f"{rate:>13.2f} {score:>9}"
        )
