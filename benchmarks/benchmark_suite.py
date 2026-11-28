# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Performance Benchmark Suite

"""SC-NeuroCore performance benchmark suite with seeded statistical reporting.

Measures throughput and latency distributions across core stochastic computing
operations using deterministic seeds, explicit warmup rounds, and repeated
measurements summarised by median, interquartile range (IQR), and 95%
confidence interval half-width.

Usage::

    python benchmarks/benchmark_suite.py                 # quick mode (default)
    python benchmarks/benchmark_suite.py --full          # thorough mode
    python benchmarks/benchmark_suite.py --markdown      # write BENCHMARKS.md
    python benchmarks/benchmark_suite.py --json          # write JSON metrics
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
import json
import math
import os
import platform
import sys
import time
import tracemalloc

import numpy as np

# Ensure local checkout source takes precedence when executed directly.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import sc_neurocore.accel.gpu_backend as gpu_backend
from sc_neurocore.accel.gpu_backend import (
    HAS_CUPY,
    gpu_pack_bitstream,
    gpu_vec_mac,
    xp,
)
from sc_neurocore.accel.vector_ops import pack_bitstream, vec_and, vec_popcount
from sc_neurocore.neurons.fixed_point_lif import (
    FixedPointBitstreamEncoder,
    FixedPointLFSR,
    FixedPointLIFNeuron,
)

DEFAULT_SEED = 42
DEFAULT_WARMUP = 2
DEFAULT_QUICK_REPEATS = 5
DEFAULT_FULL_REPEATS = 15


@dataclass
class BenchResult:
    """Statistical summary of one repeated benchmark kernel measurement."""

    name: str
    iterations: int
    total_sec: float
    throughput: str
    backend: str = "cpu"
    sample_us: tuple[float, ...] = ()
    warmup: int = DEFAULT_WARMUP
    seed: int = DEFAULT_SEED

    @property
    def avg_us(self) -> float:
        """Mean latency per iteration in microseconds."""
        if self.sample_us:
            return float(np.mean(self.sample_us))
        return (self.total_sec / self.iterations) * 1e6

    @property
    def median_us(self) -> float:
        """Median latency per iteration in microseconds across repeats."""
        if self.sample_us:
            return float(np.median(self.sample_us))
        return self.avg_us

    @property
    def iqr_us(self) -> float:
        """Interquartile range (Q3 - Q1) of latency per iteration in microseconds."""
        if len(self.sample_us) < 2:
            return 0.0
        q75, q25 = np.percentile(self.sample_us, [75.0, 25.0])
        return float(q75 - q25)

    @property
    def min_us(self) -> float:
        """Minimum repeat latency per iteration in microseconds."""
        if self.sample_us:
            return float(min(self.sample_us))
        return self.avg_us

    @property
    def max_us(self) -> float:
        """Maximum repeat latency per iteration in microseconds."""
        if self.sample_us:
            return float(max(self.sample_us))
        return self.avg_us

    @property
    def ci95_half_us(self) -> float:
        """Normal-approximation 95% confidence interval half-width in microseconds."""
        n = len(self.sample_us)
        if n < 2:
            return 0.0
        std = float(np.std(self.sample_us, ddof=1))
        return 1.96 * std / math.sqrt(n)

    def __str__(self) -> str:
        """Return a human-readable single-line benchmark summary."""
        return (
            f"{self.name:<45} | {self.backend:<5} | "
            f"{self.iterations:>8} iters | "
            f"median={self.median_us:>9.2f} us/iter (IQR={self.iqr_us:>7.2f}) | "
            f"{self.throughput}"
        )

    def md_row(self) -> str:
        """Return a Markdown table row with median, IQR, and throughput."""
        return (
            f"| {self.name} | {self.backend} | {self.iterations} | "
            f"{self.median_us:.2f} us | {self.iqr_us:.2f} us | {self.throughput} |"
        )


def _measure_samples(
    func: Callable[[], object],
    n_iters: int,
    *,
    warmup: int = DEFAULT_WARMUP,
    repeats: int = DEFAULT_QUICK_REPEATS,
) -> tuple[float, ...]:
    """Run explicit warmup rounds followed by repeated timed batches.

    Parameters
    ----------
    func : Callable[[], object]
        Zero-argument benchmark callable.
    n_iters : int
        Iterations executed inside each warmup and measurement repeat.
    warmup : int, default 2
        Number of unmeasured warmup repeats executed before timing.
    repeats : int, default 5
        Number of independent timed repeats to collect.

    Returns
    -------
    tuple[float, ...]
        Per-iteration latency in microseconds for each measured repeat.
    """
    if isinstance(n_iters, bool) or n_iters <= 0:
        raise ValueError("n_iters must be a positive integer")
    if isinstance(warmup, bool) or warmup < 0:
        raise ValueError("warmup must be a non-negative integer")
    if isinstance(repeats, bool) or repeats <= 0:
        raise ValueError("repeats must be a positive integer")

    for _ in range(warmup):
        for _ in range(n_iters):
            func()

    samples_us: list[float] = []
    for _ in range(repeats):
        start = time.perf_counter()
        for _ in range(n_iters):
            func()
        elapsed = time.perf_counter() - start
        samples_us.append((elapsed / n_iters) * 1e6)
    return tuple(samples_us)


def _median_total_sec(samples_us: tuple[float, ...], n_iters: int) -> float:
    """Return total seconds for *n_iters* at the median repeat latency."""
    median_s = float(np.median(samples_us)) * 1e-6 * n_iters
    return max(median_s, 1e-12)


def _gpu_runtime_available() -> bool:
    """Return whether CuPy is installed and its runtime has not failed closed."""
    return HAS_CUPY and not gpu_backend._GPU_RUNTIME_BROKEN


def _gpu_backend_label() -> str:
    """Return a benchmark label for the currently usable GPU backend."""
    return "CuPy" if _gpu_runtime_available() else "NumPy fallback"


def _gpu_banner_label() -> str:
    """Return a top-level backend label without claiming CUDA before first use."""
    if HAS_CUPY and not gpu_backend._GPU_RUNTIME_BROKEN:
        return "CuPy import detected; runtime checked lazily"
    return "NumPy (CPU only)"


def _synchronize_gpu_if_available() -> None:
    """Synchronise CUDA streams only while the backend is still genuinely live."""
    if _gpu_runtime_available():
        xp.cuda.Stream.null.synchronize()


def bench_lfsr(
    n_iters: int,
    *,
    warmup: int = DEFAULT_WARMUP,
    repeats: int = DEFAULT_QUICK_REPEATS,
    seed: int = DEFAULT_SEED,
) -> BenchResult:
    """Benchmark 16-bit fixed-point LFSR stepping."""
    lfsr = FixedPointLFSR(seed=0xACE1)
    samples = _measure_samples(lfsr.step, n_iters, warmup=warmup, repeats=repeats)
    t = _median_total_sec(samples, n_iters)
    msteps = n_iters / t / 1e6
    return BenchResult(
        "LFSR step (16-bit)",
        n_iters,
        t,
        f"{msteps:.2f} Mstep/s",
        sample_us=samples,
        warmup=warmup,
        seed=seed,
    )


def bench_encoder(
    n_iters: int,
    *,
    warmup: int = DEFAULT_WARMUP,
    repeats: int = DEFAULT_QUICK_REPEATS,
    seed: int = DEFAULT_SEED,
) -> BenchResult:
    """Benchmark fixed-point stochastic bitstream encoding steps."""
    enc = FixedPointBitstreamEncoder(seed_init=0xACE1)
    x = 32768

    def step() -> None:
        enc.step(x)

    samples = _measure_samples(step, n_iters, warmup=warmup, repeats=repeats)
    t = _median_total_sec(samples, n_iters)
    msteps = n_iters / t / 1e6
    return BenchResult(
        "Bitstream encoder step",
        n_iters,
        t,
        f"{msteps:.2f} Mstep/s",
        sample_us=samples,
        warmup=warmup,
        seed=seed,
    )


def bench_pack_1d(
    length: int,
    n_iters: int,
    *,
    warmup: int = DEFAULT_WARMUP,
    repeats: int = DEFAULT_QUICK_REPEATS,
    seed: int = DEFAULT_SEED,
) -> BenchResult:
    """Benchmark 1-D uint8-to-uint64 bitstream packing."""
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, size=length, dtype=np.uint8)

    def run() -> None:
        pack_bitstream(bits)

    samples = _measure_samples(run, n_iters, warmup=warmup, repeats=repeats)
    t = _median_total_sec(samples, n_iters)
    gbps = (length * n_iters) / t / 1e9
    return BenchResult(
        f"pack_bitstream 1-D ({length})",
        n_iters,
        t,
        f"{gbps:.2f} Gbit/s",
        sample_us=samples,
        warmup=warmup,
        seed=seed,
    )


def bench_pack_2d(
    batch: int,
    length: int,
    n_iters: int,
    *,
    warmup: int = DEFAULT_WARMUP,
    repeats: int = DEFAULT_QUICK_REPEATS,
    seed: int = DEFAULT_SEED,
) -> BenchResult:
    """Benchmark 2-D batched bitstream packing."""
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, size=(batch, length), dtype=np.uint8)

    def run() -> None:
        pack_bitstream(bits)

    samples = _measure_samples(run, n_iters, warmup=warmup, repeats=repeats)
    t = _median_total_sec(samples, n_iters)
    gbps = (batch * length * n_iters) / t / 1e9
    return BenchResult(
        f"pack_bitstream 2-D ({batch}x{length})",
        n_iters,
        t,
        f"{gbps:.2f} Gbit/s",
        sample_us=samples,
        warmup=warmup,
        seed=seed,
    )


def bench_vec_and(
    n_words: int,
    n_iters: int,
    *,
    warmup: int = DEFAULT_WARMUP,
    repeats: int = DEFAULT_QUICK_REPEATS,
    seed: int = DEFAULT_SEED,
) -> BenchResult:
    """Benchmark packed uint64 bitwise AND."""
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 2**63, size=n_words, dtype=np.uint64)
    b = rng.integers(0, 2**63, size=n_words, dtype=np.uint64)

    def run() -> None:
        vec_and(a, b)

    samples = _measure_samples(run, n_iters, warmup=warmup, repeats=repeats)
    t = _median_total_sec(samples, n_iters)
    gbps = (n_words * 64 * n_iters) / t / 1e9
    return BenchResult(
        f"vec_and ({n_words} words)",
        n_iters,
        t,
        f"{gbps:.2f} Gbit/s",
        sample_us=samples,
        warmup=warmup,
        seed=seed,
    )


def bench_popcount(
    n_words: int,
    n_iters: int,
    *,
    warmup: int = DEFAULT_WARMUP,
    repeats: int = DEFAULT_QUICK_REPEATS,
    seed: int = DEFAULT_SEED,
) -> BenchResult:
    """Benchmark SWAR packed uint64 popcount."""
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 2**63, size=n_words, dtype=np.uint64)

    def run() -> None:
        vec_popcount(a)

    samples = _measure_samples(run, n_iters, warmup=warmup, repeats=repeats)
    t = _median_total_sec(samples, n_iters)
    gbps = (n_words * 64 * n_iters) / t / 1e9
    return BenchResult(
        f"vec_popcount SWAR ({n_words} words)",
        n_iters,
        t,
        f"{gbps:.2f} Gbit/s",
        sample_us=samples,
        warmup=warmup,
        seed=seed,
    )


def bench_lif(
    n_iters: int,
    *,
    warmup: int = DEFAULT_WARMUP,
    repeats: int = DEFAULT_QUICK_REPEATS,
    seed: int = DEFAULT_SEED,
) -> BenchResult:
    """Benchmark Q8.8 fixed-point LIF neuron stepping."""
    neuron = FixedPointLIFNeuron()

    def run() -> None:
        neuron.step(20, 256, 128, 0)

    samples = _measure_samples(run, n_iters, warmup=warmup, repeats=repeats)
    t = _median_total_sec(samples, n_iters)
    msteps = n_iters / t / 1e6
    return BenchResult(
        "LIF neuron step (Q8.8)",
        n_iters,
        t,
        f"{msteps:.2f} Mstep/s",
        sample_us=samples,
        warmup=warmup,
        seed=seed,
    )


def bench_dense_forward(
    n_neurons: int,
    n_inputs: int,
    length: int,
    n_iters: int,
    *,
    warmup: int = DEFAULT_WARMUP,
    repeats: int = DEFAULT_QUICK_REPEATS,
    seed: int = DEFAULT_SEED,
) -> BenchResult:
    """Benchmark vectorised stochastic dense-layer forward passes."""
    from sc_neurocore.layers.vectorized_layer import VectorizedSCLayer

    rng = np.random.default_rng(seed)
    layer = VectorizedSCLayer(n_inputs=n_inputs, n_neurons=n_neurons, length=length)
    x = rng.uniform(0.0, 1.0, n_inputs).tolist()

    def run() -> None:
        layer.forward(x)

    samples = _measure_samples(run, n_iters, warmup=warmup, repeats=repeats)
    t = _median_total_sec(samples, n_iters)
    ops_per_iter = n_neurons * n_inputs * length
    gops = (ops_per_iter * n_iters) / t / 1e9
    return BenchResult(
        f"Dense forward ({n_neurons}x{n_inputs}, L={length})",
        n_iters,
        t,
        f"{gops:.2f} GOP/s (SC)",
        sample_us=samples,
        warmup=warmup,
        seed=seed,
    )


def bench_pipeline(
    n_inputs: int,
    n_steps: int,
    n_iters: int,
    *,
    warmup: int = DEFAULT_WARMUP,
    repeats: int = DEFAULT_QUICK_REPEATS,
    seed: int = DEFAULT_SEED,
) -> BenchResult:
    """Benchmark full pipeline: LFSR encode -> AND synapse -> popcount -> LIF."""

    def run() -> None:
        input_encs = [FixedPointBitstreamEncoder(seed_init=0xACE1 + i * 7) for i in range(n_inputs)]
        weight_encs = [
            FixedPointBitstreamEncoder(seed_init=0xBEEF + i * 13) for i in range(n_inputs)
        ]
        neuron = FixedPointLIFNeuron(refractory_period=0)
        x_vals = [52428] * n_inputs
        w_vals = [52428] * n_inputs

        for _ in range(n_steps):
            pre = [e.step(x) for e, x in zip(input_encs, x_vals)]
            wbits = [e.step(w) for e, w in zip(weight_encs, w_vals)]
            post = [p & w for p, w in zip(pre, wbits)]
            count = sum(post)
            i_syn = (256 * count) // n_inputs if n_inputs else 0
            neuron.step(10, 256, i_syn, 0)

    samples = _measure_samples(run, n_iters, warmup=warmup, repeats=repeats)
    t = _median_total_sec(samples, n_iters)
    total_steps = n_steps * n_iters
    ksteps = total_steps / t / 1e3
    return BenchResult(
        f"Full pipeline ({n_inputs} syn, {n_steps} steps)",
        n_iters,
        t,
        f"{ksteps:.1f} Kstep/s",
        sample_us=samples,
        warmup=warmup,
        seed=seed,
    )


def bench_gpu_pack(
    length: int,
    n_iters: int,
    *,
    warmup: int = DEFAULT_WARMUP,
    repeats: int = DEFAULT_QUICK_REPEATS,
    seed: int = DEFAULT_SEED,
) -> BenchResult:
    """Benchmark GPU or NumPy-fallback packed bitstream conversion."""
    rng = np.random.default_rng(seed)
    host_bits = rng.integers(0, 2, size=length, dtype=np.uint8)
    bits = xp.asarray(host_bits)

    def run() -> None:
        gpu_pack_bitstream(bits)
        _synchronize_gpu_if_available()

    samples = _measure_samples(run, n_iters, warmup=warmup, repeats=repeats)
    t = _median_total_sec(samples, n_iters)
    gbps = (length * n_iters) / t / 1e9
    return BenchResult(
        f"gpu_pack_bitstream ({length})",
        n_iters,
        t,
        f"{gbps:.2f} Gbit/s",
        backend="gpu" if _gpu_runtime_available() else "cpu",
        sample_us=samples,
        warmup=warmup,
        seed=seed,
    )


def bench_gpu_mac(
    n_neurons: int,
    n_inputs: int,
    n_words: int,
    n_iters: int,
    *,
    warmup: int = DEFAULT_WARMUP,
    repeats: int = DEFAULT_QUICK_REPEATS,
    seed: int = DEFAULT_SEED,
) -> BenchResult:
    """Benchmark GPU or NumPy-fallback packed stochastic MAC."""
    rng = np.random.default_rng(seed)
    w = xp.asarray(rng.integers(0, 2**63, size=(n_neurons, n_inputs, n_words), dtype=np.uint64))
    inp = xp.asarray(rng.integers(0, 2**63, size=(n_inputs, n_words), dtype=np.uint64))

    def run() -> None:
        gpu_vec_mac(w, inp)
        _synchronize_gpu_if_available()

    samples = _measure_samples(run, n_iters, warmup=warmup, repeats=repeats)
    t = _median_total_sec(samples, n_iters)
    ops = n_neurons * n_inputs * n_words * 64 * n_iters
    gops = ops / t / 1e9
    return BenchResult(
        f"gpu_vec_mac ({n_neurons}x{n_inputs}x{n_words}w)",
        n_iters,
        t,
        f"{gops:.2f} GOP/s",
        backend="gpu" if _gpu_runtime_available() else "cpu",
        sample_us=samples,
        warmup=warmup,
        seed=seed,
    )


def bench_bitstream_length_scaling(
    n_runs: int = DEFAULT_QUICK_REPEATS,
    *,
    warmup: int = DEFAULT_WARMUP,
    seed: int = DEFAULT_SEED,
) -> list[BenchResult]:
    """Measure dense forward scaling with bitstream length L for 32x16 networks."""
    from sc_neurocore.layers.vectorized_layer import VectorizedSCLayer

    n_inputs, n_neurons = 32, 16
    lengths = [128, 256, 512, 1024, 2048, 4096]
    results: list[BenchResult] = []
    rng = np.random.default_rng(seed)

    print(f"\n{'Config':<28} | {'Median Time (ms)':>16} | {'Throughput (Mbit/s)':>20}")
    print("-" * 72)

    for length in lengths:
        layer = VectorizedSCLayer(n_inputs=n_inputs, n_neurons=n_neurons, length=length)
        x = rng.uniform(0.0, 1.0, n_inputs).tolist()

        def run(current_layer: VectorizedSCLayer = layer, current_x: list[float] = x) -> None:
            current_layer.forward(current_x)

        samples = _measure_samples(run, 1, warmup=warmup, repeats=n_runs)
        median_s = _median_total_sec(samples, 1)
        total_bits = n_neurons * n_inputs * length
        throughput_mbps = total_bits / median_s / 1e6

        print(
            f"  32x16, L={length:<5d}            | {median_s * 1e3:>14.2f}ms | {throughput_mbps:>17.1f}"
        )

        results.append(
            BenchResult(
                f"Length scaling L={length}",
                1,
                median_s,
                f"{throughput_mbps:.1f} Mbit/s",
                sample_us=samples,
                warmup=warmup,
                seed=seed,
            )
        )

    return results


def bench_memory_footprint(*, seed: int = DEFAULT_SEED) -> list[BenchResult]:
    """Measure peak memory allocation via tracemalloc for varying network sizes."""
    from sc_neurocore.layers.vectorized_layer import VectorizedSCLayer

    configs = [
        (32, 16, "tiny"),
        (64, 32, "small"),
        (128, 64, "medium"),
        (256, 128, "large"),
    ]
    length = 1024
    results: list[BenchResult] = []
    rng = np.random.default_rng(seed)

    print(
        f"\n{'Config':<20} | {'Weight Matrix (MB)':>18} | {'Peak Alloc (MB)':>16} | {'Forward Time (ms)':>18}"
    )
    print("-" * 80)

    for n_inputs, n_neurons, label in configs:
        weight_bytes = n_neurons * n_inputs * 8
        x = rng.uniform(0.0, 1.0, n_inputs).tolist()

        tracemalloc.start()
        tracemalloc.reset_peak()

        layer = VectorizedSCLayer(n_inputs=n_inputs, n_neurons=n_neurons, length=length)
        t0 = time.perf_counter()
        layer.forward(x)
        fwd_s = time.perf_counter() - t0
        fwd_ms = fwd_s * 1e3

        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        weight_mb = weight_bytes / (1024 * 1024)
        peak_mb = peak_bytes / (1024 * 1024)

        tag = f"  {n_inputs}x{n_neurons} ({label})"
        print(f"{tag:<20}| {weight_mb:>16.3f}  | {peak_mb:>14.2f}  | {fwd_ms:>16.2f}")

        results.append(
            BenchResult(
                f"Memory {n_inputs}x{n_neurons} ({label})",
                1,
                fwd_s,
                f"peak={peak_mb:.2f} MB, weights={weight_mb:.3f} MB",
                sample_us=(fwd_s * 1e6,),
                warmup=0,
                seed=seed,
            )
        )

    return results


def run_benchmarks(
    full: bool = False,
    *,
    seed: int = DEFAULT_SEED,
    warmup: int = DEFAULT_WARMUP,
    repeats: int | None = None,
) -> list[BenchResult]:
    """Execute the full suite of SC-NeuroCore performance benchmarks."""
    results: list[BenchResult] = []
    scale = 10 if full else 1
    active_repeats = (
        repeats
        if repeats is not None
        else (DEFAULT_FULL_REPEATS if full else DEFAULT_QUICK_REPEATS)
    )

    print("=" * 80)
    print("  SC-NeuroCore Benchmark Suite")
    print(f"  Backend: {_gpu_banner_label()}")
    print(
        f"  Mode: {'full' if full else 'quick'} | seed={seed} warmup={warmup} repeats={active_repeats}"
    )
    print("=" * 80)

    print("\n--- Scalar Primitives ---")
    for res in [
        bench_lfsr(100_000 * scale, warmup=warmup, repeats=active_repeats, seed=seed),
        bench_encoder(100_000 * scale, warmup=warmup, repeats=active_repeats, seed=seed),
        bench_lif(100_000 * scale, warmup=warmup, repeats=active_repeats, seed=seed),
    ]:
        results.append(res)
        print(res)

    print("\n--- Packed Bitstream Operations (NumPy) ---")
    for res in [
        bench_pack_1d(1024, 1000 * scale, warmup=warmup, repeats=active_repeats, seed=seed),
        bench_pack_1d(65536, 200 * scale, warmup=warmup, repeats=active_repeats, seed=seed),
        bench_pack_2d(64, 1024, 200 * scale, warmup=warmup, repeats=active_repeats, seed=seed),
        bench_vec_and(1024, 5000 * scale, warmup=warmup, repeats=active_repeats, seed=seed),
        bench_popcount(1024, 5000 * scale, warmup=warmup, repeats=active_repeats, seed=seed),
    ]:
        results.append(res)
        print(res)

    print("\n--- Dense Layer Forward ---")
    for res in [
        bench_dense_forward(
            16, 8, 256, 50 * scale, warmup=warmup, repeats=active_repeats, seed=seed
        ),
        bench_dense_forward(
            64, 32, 1024, 10 * scale, warmup=warmup, repeats=active_repeats, seed=seed
        ),
    ]:
        results.append(res)
        print(res)

    print("\n--- Full Pipeline (encode->synapse->neuron) ---")
    for res in [
        bench_pipeline(4, 256, 20 * scale, warmup=warmup, repeats=active_repeats, seed=seed),
        bench_pipeline(16, 256, 5 * scale, warmup=warmup, repeats=active_repeats, seed=seed),
    ]:
        results.append(res)
        print(res)

    print(f"\n--- GPU Backend ({_gpu_backend_label()}) ---")
    for res in [
        bench_gpu_pack(65536, 200 * scale, warmup=warmup, repeats=active_repeats, seed=seed),
        bench_gpu_mac(64, 32, 16, 100 * scale, warmup=warmup, repeats=active_repeats, seed=seed),
    ]:
        results.append(res)
        print(res)

    print("\n--- Bitstream Length Scaling (32x16 dense) ---")
    results.extend(bench_bitstream_length_scaling(n_runs=active_repeats, warmup=warmup, seed=seed))

    print("\n--- Memory Footprint (L=1024) ---")
    results.extend(bench_memory_footprint(seed=seed))

    return results


def write_markdown(
    results: list[BenchResult],
    path: str = "BENCHMARKS.md",
    *,
    seed: int = DEFAULT_SEED,
    warmup: int = DEFAULT_WARMUP,
    repeats: int = DEFAULT_QUICK_REPEATS,
) -> None:
    """Write statistical benchmark summaries as a Markdown table."""
    lines = [
        "# SC-NeuroCore Performance Benchmarks",
        "",
        f"Generated on: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"Backend: {'CuPy (CUDA)' if _gpu_runtime_available() else 'NumPy (CPU only)'}",
        f"Seed: {seed} | Warmup: {warmup} | Repeats: {repeats}",
        f"Python: {platform.python_version()} | NumPy: {np.__version__}",
        "",
        "| Benchmark | Backend | Iterations | Median Latency | IQR | Throughput |",
        "|-----------|---------|------------|----------------|-----|------------|",
    ]
    for result in results:
        lines.append(result.md_row())
    lines.append("")

    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    print(f"\nWrote benchmark results to {path}")


def write_json(
    results: list[BenchResult],
    path: str = "benchmark_results.json",
    *,
    seed: int = DEFAULT_SEED,
    warmup: int = DEFAULT_WARMUP,
    repeats: int = DEFAULT_QUICK_REPEATS,
) -> None:
    """Write statistical benchmark summaries and provenance as JSON."""
    py_ver = platform.python_version()
    np_ver = np.__version__
    plat = platform.platform()
    entries = [
        {
            "name": result.name,
            "unit": "us/iter",
            "value": round(result.median_us, 2),
            "median_us": round(result.median_us, 4),
            "avg_us": round(result.avg_us, 4),
            "iqr_us": round(result.iqr_us, 4),
            "ci95_half_us": round(result.ci95_half_us, 4),
            "min_us": round(result.min_us, 4),
            "max_us": round(result.max_us, 4),
            "repeats": len(result.sample_us) if result.sample_us else repeats,
            "warmup": result.warmup if result.sample_us else warmup,
            "seed": result.seed if result.sample_us else seed,
            "python_version": py_ver,
            "numpy_version": np_ver,
            "platform": plat,
            "extra": result.throughput,
        }
        for result in results
    ]
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(entries, handle, indent=2)
    print(f"\nWrote JSON results to {path}")


def main() -> None:
    """Parse CLI arguments and run the benchmark suite."""
    parser = argparse.ArgumentParser(description="SC-NeuroCore Benchmark Suite")
    parser.add_argument(
        "--full", action="store_true", help="Run thorough benchmarks (10x iterations)"
    )
    parser.add_argument("--markdown", action="store_true", help="Write results to BENCHMARKS.md")
    parser.add_argument("--json", action="store_true", help="Write results as JSON for CI")
    parser.add_argument(
        "--seed", type=int, default=DEFAULT_SEED, help="Deterministic RNG seed (default: 42)"
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=DEFAULT_WARMUP,
        help="Warmup rounds before timing (default: 2)",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=None,
        help="Measured repeats per benchmark (default: 5 quick, 15 full)",
    )
    args = parser.parse_args()
    active_repeats = (
        args.repeats
        if args.repeats is not None
        else (DEFAULT_FULL_REPEATS if args.full else DEFAULT_QUICK_REPEATS)
    )

    results = run_benchmarks(
        full=args.full,
        seed=args.seed,
        warmup=args.warmup,
        repeats=active_repeats,
    )

    print(f"\n{'=' * 80}")
    print(f"  {len(results)} benchmarks complete.")
    print(f"{'=' * 80}")

    out_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(out_dir, exist_ok=True)

    if args.markdown:
        write_markdown(
            results,
            os.path.join(out_dir, "BENCHMARKS.md"),
            seed=args.seed,
            warmup=args.warmup,
            repeats=active_repeats,
        )

    if args.json:
        write_json(
            results,
            os.path.join(out_dir, "benchmark_results.json"),
            seed=args.seed,
            warmup=args.warmup,
            repeats=active_repeats,
        )


if __name__ == "__main__":
    main()
