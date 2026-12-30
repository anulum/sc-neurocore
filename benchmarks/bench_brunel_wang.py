# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — source/binary-bound five-runtime Brunel-Wang benchmark

"""Measure complete Brunel-Wang trajectories without production-speed claims."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import statistics
import time
from typing import cast

import numpy as np

from benchmarks._measured_lanes import (
    binary_hashes,
    measured_lanes,
    runtime_environment,
    verify_rust_safety,
)
from sc_neurocore.accel import brunel_wang as backends
from sc_neurocore.neurons.models.brunel_wang import BrunelWangNeuron

REPOSITORY = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = REPOSITORY / "benchmarks/results/bench_brunel_wang.json"
BACKENDS = ("python", "rust", "julia", "go", "mojo")
KERNEL = backends.KERNEL
PARITY_ATOL = backends.PARITY_ATOL
N_STEPS = 200_000
N_REPEATS = 3
SOURCE_PATHS = (
    "benchmarks/_measured_lanes.py",
    "benchmarks/bench_brunel_wang.py",
    "bridge/sc_neurocore_engine/__init__.py",
    "engine/src/bindings/population/brunel_wang.rs",
    "engine/src/neurons/simple_spiking/brunel_wang.rs",
    "hdl/formal/catalogue/sc_brunel_wang.v",
    "src/sc_neurocore/accel/brunel_wang.py",
    "src/sc_neurocore/accel/go/brunel_wang/brunel_wang.go",
    "src/sc_neurocore/accel/go/services/brunel_wang.go",
    "src/sc_neurocore/accel/julia/neurons/brunel_wang.jl",
    "src/sc_neurocore/accel/mojo/brunel_wang/brunel_wang.mojo",
    "src/sc_neurocore/accel/rust/safety/brunel_wang.rs",
    "src/sc_neurocore/neurons/model_descriptors/BrunelWangNeuron.toml",
    "src/sc_neurocore/neurons/model_schemas/brunel_wang.json",
    "src/sc_neurocore/neurons/model_schemas/brunel_wang.toml",
    "src/sc_neurocore/neurons/models/brunel_wang.py",
    "src/sc_neurocore/neurons/reference_trace_data/brunel_wang_2001_pyramidal.json",
)


def _sha256(path: Path) -> str:
    """Return one binary SHA-256 digest."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_hashes() -> dict[str, str]:
    """Bind every maintained implementation surface used by this result."""
    return {relative: _sha256(REPOSITORY / relative) for relative in SOURCE_PATHS}


def _gates(steps: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    index = np.arange(steps, dtype=np.float64)
    return (
        20.0 + 6.0 * np.sin(index * 0.071),
        40.0 + 12.0 * np.cos(index * 0.053),
        200.0 + 60.0 * np.sin(index * 0.037 + 0.2),
        25.0 + 10.0 * np.cos(index * 0.089),
    )


def _run_backend(backend: str, steps: int) -> backends.BrunelWangResult:
    """Run one fresh, complete batch through the public model dispatcher."""
    result = BrunelWangNeuron().simulate(*_gates(steps), backend=backend)
    return cast(backends.BrunelWangResult, result)


def _trace_hash(result: backends.BrunelWangResult) -> str:
    values = np.column_stack((result["voltages"], result["refractory"], result["events"]))
    return hashlib.sha256(np.ascontiguousarray(values, dtype="<f8").tobytes()).hexdigest()


def _measure(backend: str, steps: int, repeats: int) -> tuple[list[int], backends.BrunelWangResult]:
    _run_backend(backend, min(256, steps))
    samples: list[int] = []
    result = _run_backend(backend, 0)
    for _ in range(repeats):
        start = time.perf_counter_ns()
        result = _run_backend(backend, steps)
        samples.append(time.perf_counter_ns() - start)
    return samples, result


def build_payload(steps: int, repeats: int) -> tuple[dict[str, object], bool]:
    """Measure every lane of this host and return their aggregate verdict.

    Parameters
    ----------
    steps : int
        Time steps of the batch.
    repeats : int
        Measured calls of each lane.

    Returns
    -------
    tuple[dict[str, object], bool]
        The report, and whether all five lanes were measured and agree.
    """
    reference: backends.BrunelWangResult | None = None
    rows: dict[str, dict[str, object]] = {}
    order: list[tuple[int, str]] = []
    passed = True
    for backend in BACKENDS:
        if not backends.backend_available(backend):
            rows[backend] = {"available": False, "used": False, "reason": "runtime unavailable"}
            passed = False
            continue
        samples, result = _measure(backend, steps, repeats)
        if reference is None:
            reference = result
        assert reference is not None
        tolerance = PARITY_ATOL[backend]
        voltages = cast(np.ndarray, result["voltages"])
        refractory = cast(np.ndarray, result["refractory"])
        ref_voltages = cast(np.ndarray, reference["voltages"])
        ref_refractory = cast(np.ndarray, reference["refractory"])
        event_exact = bool(np.array_equal(result["events"], reference["events"]))
        max_gap = max(
            float(np.max(np.abs(voltages - ref_voltages), initial=0.0)),
            float(np.max(np.abs(refractory - ref_refractory), initial=0.0)),
            abs(float(result["v_final"]) - float(reference["v_final"])),
            abs(float(result["ref_final"]) - float(reference["ref_final"])),
        )
        parity = max_gap <= tolerance and event_exact
        median = int(statistics.median(samples))
        order.append((median, backend))
        rows[backend] = {
            "available": True,
            "used": True,
            "samples_ns": samples,
            "median_ns": median,
            "ns_per_step": median / max(1, steps),
            "parity_max_abs_diff": max_gap,
            "parity_tolerance": tolerance,
            "events_exact": event_exact,
            "event_count": int(np.sum(cast(np.ndarray, result["events"]))),
            "trace_matches_python": parity,
            "trace_sha256": _trace_hash(result),
        }
        passed = passed and parity
    safety = verify_rust_safety(REPOSITORY, "brunel_wang")
    measured = measured_lanes(rows)
    passed = passed and bool(safety["passed"])
    payload: dict[str, object] = {
        "schema_version": "sc-neurocore.polyglot-benchmark.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "kernel": KERNEL,
        "model": "BrunelWangNeuron",
        "evidence_class": "local_regression",
        "production_speed_claim": False,
        "hardware_measurement_claimed": False,
        "network_behavior_claimed": False,
        "configuration": {"steps": steps, "repeats": repeats, "dt_ms": 0.1},
        "meta": {
            "single_cpu_pinned": len(os.sched_getaffinity(0)) == 1,
            "exclusive_cpu_isolation_claimed": False,
        },
        "environment": runtime_environment(REPOSITORY, "brunel_wang", measured),
        "source_hashes": _source_hashes(),
        "binary_hashes": binary_hashes(REPOSITORY, "brunel_wang", measured),
        "verification": {"rust_safety": safety},
        "backends": rows,
        "measured_order": [name for _, name in sorted(order)],
        "passed": passed,
    }
    return payload, passed


def main(argv: list[str] | None = None) -> int:
    """Run the benchmark and write its evidence when every lane agrees with Python.

    Parameters
    ----------
    argv : list of str or None
        Command-line arguments, or the process arguments when omitted.

    Returns
    -------
    int
        ``0`` after writing the record, ``2`` for a refused request and ``3``
        when a lane is absent or differs. The report is printed then and no
        file is written.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--steps", type=int, default=N_STEPS)
    parser.add_argument("--repeats", type=int, default=N_REPEATS)
    args = parser.parse_args(argv)
    if args.steps < 1 or args.repeats < 1:
        parser.error("steps and repeats must be positive")
    if hasattr(os, "sched_getaffinity") and len(os.sched_getaffinity(0)) != 1:
        print("benchmark requires taskset pinning to one logical CPU")
        return 2
    payload, passed = build_payload(args.steps, args.repeats)
    if not passed:
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 3
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
