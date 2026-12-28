#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Spike codec library benchmark

"""Compare five lossless raster codecs on four seeded synthetic workloads.

The configuration heuristic describes the application. The smallest complete
packet depends on the actual data. Timings are single warm whole-raster calls
on this host, including binding overhead but excluding generation and checks.
Use the installed recording benchmark for repeated measurements.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
import platform
import time
from typing import TypedDict

import numpy as np
from numpy.typing import NDArray

from sc_neurocore.spike_codec import (
    AERSpikeCodec,
    DeltaSpikeCodec,
    PredictiveCompressionResult,
    PredictiveSpikeCodec,
    SpikeCodec,
    StreamingSpikeCodec,
    get_codec,
    list_codecs,
    recommend_codec,
)

Raster = NDArray[np.int8]
RasterCodec = (
    SpikeCodec | PredictiveSpikeCodec | DeltaSpikeCodec | StreamingSpikeCodec | AERSpikeCodec
)


@dataclass(frozen=True)
class Scenario:
    """Specify the simulated clock and constraints independently of the printed label."""

    label: str
    sample_rate_hz: int
    latency_ms: float
    correlated: bool = False
    neuromorphic: bool = False


class BenchmarkResult(TypedDict):
    """Describe a verified whole-raster packet and one warm call in each direction."""

    codec: str
    backend: str
    ratio: float
    compress_ms: float
    decompress_ms: float
    compressed_bytes: int
    packet_sha256: str
    prediction_accuracy: float | None
    lossless: bool


def generate_bci_data(rng: np.random.RandomState) -> Raster:
    """Draw independent spike times for 1,024 channels over one second at 20 kHz.

    Parameters
    ----------
    rng : np.random.RandomState
        Shared generator advanced in scenario order.

    Returns
    -------
    Raster
        Binary int8 samples with 20,000 time steps and 1,024 channels.
    """
    T, N = 20000, 1024
    spikes = np.zeros((T, N), dtype=np.int8)
    for n in range(N):
        rate = rng.uniform(0.5, 5.0)  # Hz
        n_spikes = int(rate * T / 20000)
        times = rng.choice(T, size=min(n_spikes, T), replace=False)
        spikes[times, n] = 1
    return spikes


def generate_probe_data(rng: np.random.RandomState) -> Raster:
    """Draw eight-channel groups with shared events and independent noise.

    Parameters
    ----------
    rng : np.random.RandomState
        Shared generator advanced in scenario order.

    Returns
    -------
    Raster
        Binary int8 samples with 10,000 time steps and 384 channels.
    """
    T, N = 10000, 384
    group_size = 8
    spikes = np.zeros((T, N), dtype=np.int8)
    for g in range(N // group_size):
        base = (rng.random(T) < 0.02).astype(np.int8)
        for c in range(group_size):
            ch = g * group_size + c
            noise = (rng.random(T) < 0.005).astype(np.int8)
            spikes[:, ch] = (base | noise).astype(np.int8)
    return spikes


def generate_neuromorphic_data(rng: np.random.RandomState) -> Raster:
    """Draw independent events with a probability of 1% per raster cell.

    Parameters
    ----------
    rng : np.random.RandomState
        Shared generator advanced in scenario order.

    Returns
    -------
    Raster
        Binary int8 samples with 5,000 time steps and 256 channels.
    """
    T, N = 5000, 256
    return (rng.random((T, N)) < 0.01).astype(np.int8)


def generate_realtime_data(rng: np.random.RandomState) -> Raster:
    """Draw independent events with a probability of 2% per raster cell.

    Parameters
    ----------
    rng : np.random.RandomState
        Shared generator advanced in scenario order.

    Returns
    -------
    Raster
        Binary int8 samples with 2,000 time steps and 128 channels.
    """
    T, N = 2000, 128
    return (rng.random((T, N)) < 0.02).astype(np.int8)


def benchmark_codec(
    codec: RasterCodec, spikes: Raster, name: str, *, reference: bytes | None = None
) -> BenchmarkResult:
    """Check a raster round trip before and after timing a complete packet.

    Parameters
    ----------
    codec : RasterCodec
        Configured lossless encoder and decoder.
    spikes : Raster
        Binary int8 raster in time-by-channel order.
    name : str
        Raster factory name for the report.
    reference : bytes | None, default=None
        Agreed preflight packet for a paired run. A standalone run encodes
        its own reference before timing.

    Returns
    -------
    BenchmarkResult
        Size relative to one bit per cell, SHA-256 of the timed packet, whole-raster
        times in milliseconds and the fraction of correctly predicted cells for predictors.

    Raises
    ------
    ValueError
        If the codec reports a lossy mode or the timed packet differs from the reference.

    Notes
    -----
    The NumPy checks propagate AssertionError when either reconstruction
    differs in shape, dtype or values.
    """
    if reference is None:
        reference, _ = codec.compress(spikes)
    np.testing.assert_array_equal(codec.decompress(reference, *spikes.shape), spikes, strict=True)
    t0 = time.perf_counter_ns()
    data, info = codec.compress(spikes)
    t1 = time.perf_counter_ns()
    recovered = codec.decompress(data, *spikes.shape)
    t2 = time.perf_counter_ns()
    if not info.lossless:
        raise ValueError(f"{name} comparison requires lossless mode")
    if data != reference:
        raise ValueError(f"{name} timed packet differs from the verified reference")
    np.testing.assert_array_equal(recovered, spikes, strict=True)
    return {
        "codec": name,
        "backend": codec.backend,
        "ratio": spikes.size / (8 * len(data)),
        "compress_ms": (t1 - t0) / 1e6,
        "decompress_ms": (t2 - t1) / 1e6,
        "compressed_bytes": len(data),
        "packet_sha256": sha256(data).hexdigest(),
        "prediction_accuracy": (
            info.prediction_accuracy if isinstance(info, PredictiveCompressionResult) else None
        ),
        "lossless": info.lossless,
    }


def verify_pair(first: RasterCodec, second: RasterCodec, spikes: Raster) -> bytes:
    """Require equal packets and exact cross-decoding for identical raster settings.

    Parameters
    ----------
    first : RasterCodec
        Lossless codec for the first backend.
    second : RasterCodec
        The same codec and settings on the second backend.
    spikes : Raster
        Binary int8 time-by-channel raster shared by both encoders.

    Returns
    -------
    bytes
        Reference bytes for both timed encodes.

    Raises
    ------
    ValueError
        If either encoder reports a lossy mode or the two packets differ.

    Notes
    -----
    The NumPy checks propagate AssertionError when either cross-decoded
    array differs from the input.
    """
    left, left_info = first.compress(spikes)
    right, right_info = second.compress(spikes)
    if not left_info.lossless or not right_info.lossless:
        raise ValueError("Paired comparison requires lossless mode on both backends")
    if left != right:
        raise ValueError(f"{type(first).__name__} packet bytes differ between backends")
    for reader, packet in ((first, right), (second, left)):
        np.testing.assert_array_equal(reader.decompress(packet, *spikes.shape), spikes, strict=True)
    return left


def print_table(results: list[BenchmarkResult], scenario: str) -> None:
    """Display verified packets in size order and name every tied minimum.

    Parameters
    ----------
    results : list[BenchmarkResult]
        Measurements on one raster with a common one-bit denominator.
    scenario : str
        Workload label for the printed table.

    Raises
    ------
    ValueError
        If no results were supplied or any reconstruction failed.
    """
    if not results or not all(row["lossless"] for row in results):
        raise ValueError("Ranking requires verified lossless packets")
    ordered = sorted(results, key=lambda row: row["compressed_bytes"])
    print(f"\n{scenario}")
    print(
        f"{'Codec':<12} {'Backend':<8} {'Ratio':>8} {'Enc (ms)':>10} {'Dec (ms)':>10} {'Bytes':>10}"
    )
    for row in ordered:
        print(
            f"{row['codec']:<12} {row['backend']:<8} {row['ratio']:>7.1f}x "
            f"{row['compress_ms']:>10.2f} {row['decompress_ms']:>10.2f} "
            f"{row['compressed_bytes']:>10,}"
        )
    size = ordered[0]["compressed_bytes"]
    smallest = sorted({row["codec"] for row in ordered if row["compressed_bytes"] == size})
    print(f"Smallest lossless packet ({size:,} bytes): {', '.join(smallest)}")


def compare(scenario: Scenario, spikes: Raster, backend: str) -> None:
    """Print the five packet sizes separately from the configuration heuristic.

    Parameters
    ----------
    scenario : Scenario
        Simulated sample clock, latency target and routing requirements.
    spikes : Raster
        Nonempty binary int8 raster shared by all runs.
    backend : str
        A factory backend or "both" for paired Python and Rust checks.

    Notes
    -----
    The application settings match the selection rules in the spike codec
    tutorial. A failed round trip or backend disagreement stops the comparison.
    """
    rows, channels = spikes.shape
    count = int(spikes.sum())
    suggested = recommend_codec(
        n_channels=channels,
        firing_rate=count * scenario.sample_rate_hz / spikes.size,
        latency_ms=scenario.latency_ms,
        correlated=scenario.correlated,
        neuromorphic=scenario.neuromorphic,
    )
    results: list[BenchmarkResult] = []
    routes = ("python", "rust") if backend == "both" else (backend,)
    for name in list_codecs():
        codecs = [get_codec(name, backend=route) for route in routes]
        reference = verify_pair(codecs[0], codecs[1], spikes) if backend == "both" else None
        results.extend(
            benchmark_codec(codec, spikes, name, reference=reference) for codec in codecs
        )
    print_table(results, scenario.label)
    print(
        f"{rows}x{channels} at {scenario.sample_rate_hz} Hz, {count:,} spikes "
        f"({count / spikes.size:.3%} occupancy)"
    )
    print(f"Configuration heuristic ({scenario.latency_ms:g} ms target): {suggested}")


def main(argv: Sequence[str] | None = None) -> None:
    """Run the four seeded comparisons, aborting on the first invalid reconstruction.

    Parameters
    ----------
    argv : Sequence[str] | None, default=None
        Command arguments without the script name. By default read the command line.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("auto", "python", "rust", "both"), default="auto")
    args = parser.parse_args(argv)
    rng = np.random.RandomState(42)
    print(
        f"{platform.system()} {platform.machine()}, Python {platform.python_version()}, NumPy {np.__version__}"
    )
    print("One bit per raster cell. Times cover one warm whole-raster call per direction.")
    for scenario, generate in (
        (Scenario("Sparse implant raster", 20000, 5), generate_bci_data),
        (Scenario("Grouped probe raster", 30000, 5, correlated=True), generate_probe_data),
        (Scenario("Neuromorphic routing", 20000, 5, neuromorphic=True), generate_neuromorphic_data),
        (Scenario("Independent 20-sample frames", 20000, 1), generate_realtime_data),
    ):
        compare(scenario, generate(rng), args.backend)
    print("\nAll codecs lossless: YES")


if __name__ == "__main__":
    main()
