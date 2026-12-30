# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — source/binary-bound five-runtime Compte benchmark

"""Measure complete Compte trajectories without production-speed claims."""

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
import numpy.typing as npt

from benchmarks._measured_lanes import (
    binary_hashes,
    measured_lanes,
    runtime_environment,
    verify_rust_safety,
)
from sc_neurocore.accel import compte_wm as backends
from sc_neurocore.neurons.models.compte_wm import CompteWMNeuron

REPOSITORY = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = REPOSITORY / "benchmarks/results/bench_compte_wm.json"
BACKENDS = ("python", "rust", "julia", "go", "mojo")
KERNEL = backends.KERNEL
PARITY_ATOL = backends.PARITY_ATOL
N_STEPS = 200_000
N_REPEATS = 3
SOURCE_PATHS = (
    "benchmarks/_measured_lanes.py",
    "benchmarks/bench_compte_wm.py",
    "engine/src/bindings/rate/compte_wm.rs",
    "engine/src/neurons/rate/compte_wm.rs",
    "hdl/formal/catalogue/sc_compte_wm.v",
    "src/sc_neurocore/accel/compte_wm.py",
    "src/sc_neurocore/accel/go/compte_wm/compte_wm.go",
    "src/sc_neurocore/accel/go/services/compte_wm.go",
    "src/sc_neurocore/accel/julia/neurons/compte_wm.jl",
    "src/sc_neurocore/accel/mojo/compte_wm/compte_wm.mojo",
    "src/sc_neurocore/accel/rust/safety/compte_wm.rs",
    "src/sc_neurocore/neurons/model_descriptors/CompteWMNeuron.toml",
    "src/sc_neurocore/neurons/model_schemas/compte_wm.json",
    "src/sc_neurocore/neurons/model_schemas/compte_wm.toml",
    "src/sc_neurocore/neurons/models/compte_wm.py",
    "src/sc_neurocore/neurons/reference_trace_data/compte_wm_2000_pyramidal.json",
)
_TRACE_KEYS = ("voltages", "s_ampa", "s_nmda", "x_nmda", "s_gaba", "refractory")
FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_hashes() -> dict[str, str]:
    return {relative: _sha256(REPOSITORY / relative) for relative in SOURCE_PATHS}


def _inputs(steps: int) -> tuple[FloatArray, IntArray, IntArray, IntArray]:
    index = np.arange(steps)
    return (
        1.0 + 0.2 * np.sin(index * 0.03),
        (index % 17 == 0).astype(np.int64),
        (index % 11 == 0).astype(np.int64),
        (index % 23 == 0).astype(np.int64),
    )


def _run_backend(backend: str, steps: int) -> backends.CompteWMResult:
    return cast(
        backends.CompteWMResult, CompteWMNeuron().simulate(*_inputs(steps), backend=backend)
    )


def _trace_hash(result: backends.CompteWMResult) -> str:
    values = np.column_stack(
        (
            *(cast(FloatArray, result[key]) for key in _TRACE_KEYS),
            cast(IntArray, result["events"]),
        )
    )
    return hashlib.sha256(np.ascontiguousarray(values, dtype="<f8").tobytes()).hexdigest()


def _measure(backend: str, steps: int, repeats: int) -> tuple[list[int], backends.CompteWMResult]:
    _run_backend(backend, min(256, steps))
    samples: list[int] = []
    result = _run_backend(backend, 0)
    for _ in range(repeats):
        start = time.perf_counter_ns()
        result = _run_backend(backend, steps)
        samples.append(time.perf_counter_ns() - start)
    return samples, result


def build_payload(steps: int, repeats: int) -> tuple[dict[str, object], bool]:
    """Measure every lane of this host and return their aggregate parity verdict.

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
    reference: backends.CompteWMResult | None = None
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
        max_gap = 0.0
        for key in _TRACE_KEYS:
            max_gap = max(
                max_gap,
                float(
                    np.max(
                        np.abs(cast(FloatArray, result[key]) - cast(FloatArray, reference[key])),
                        initial=0.0,
                    )
                ),
            )
        event_exact = bool(np.array_equal(result["events"], reference["events"]))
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
            "event_count": int(np.sum(cast(IntArray, result["events"]))),
            "trace_matches_python": parity,
            "trace_sha256": _trace_hash(result),
        }
        passed = passed and parity
    safety = verify_rust_safety(REPOSITORY, "compte_wm")
    measured = measured_lanes(rows)
    passed = passed and bool(safety["passed"])
    payload: dict[str, object] = {
        "schema_version": "sc-neurocore.polyglot-benchmark.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "kernel": KERNEL,
        "model": "CompteWMNeuron",
        "evidence_class": "local_regression",
        "production_speed_claim": False,
        "hardware_measurement_claimed": False,
        "network_behavior_claimed": False,
        "configuration": {
            "steps": steps,
            "repeats": repeats,
            "dt_ms": 0.02,
            "event_periods": {"recurrent_nmda": 17, "external_ampa": 11, "inhibitory_gabaa": 23},
        },
        "meta": {
            "single_cpu_pinned": len(os.sched_getaffinity(0)) == 1,
            "exclusive_cpu_isolation_claimed": False,
        },
        "environment": runtime_environment(REPOSITORY, "compte_wm", measured),
        "source_hashes": _source_hashes(),
        "binary_hashes": binary_hashes(REPOSITORY, "compte_wm", measured),
        "rust_safety": safety,
        "results": rows,
        "observed_order_fastest_first": [backend for _, backend in sorted(order)],
        "passed": passed,
    }
    return payload, passed


def main() -> int:
    """Run the benchmark and write its source- and binary-bound evidence.

    Returns
    -------
    int
        ``0`` when all five lanes were measured and agree with Python, ``1``
        otherwise. The record is written either way, carrying its own
        ``passed`` verdict, so a failed run is visible rather than absent.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=N_STEPS)
    parser.add_argument("--repeats", type=int, default=N_REPEATS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.steps < 1 or args.repeats < 1:
        parser.error("steps and repeats must be positive")
    payload, passed = build_payload(args.steps, args.repeats)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
