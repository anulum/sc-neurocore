# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Reproducible benchmark for the Potjans-Diesmann cortical column

"""Reproducible benchmark for ``network.cortical_column.CorticalColumn``.

Measures the wall-clock time of building and simulating a column at the operating points of
``WORKLOADS``. SciPy computes each of them. The native backends multiply stacked delay matrices,
which a column has only with the distribution of delays, so they are measured only there.

A backend that the host does not have is recorded as absent, with the reason that the column gives.
Every native run is compared with the SciPy run of the same workload: both have the same network and
the same background, so a population with another firing rate ends the program with the exit code 4,
and nothing is written.

The record holds one entry for each run, with the published firing rates beside the measured ones,
and the digest of each source that it was measured with. The first run of a backend includes the time
to open it, and with Julia the time to compile the product. Times from a host that does other work are
context for this host and no statement about the speed of a backend.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

_REPOSITORY = Path(__file__).resolve().parents[1]
# The program runs from a checkout without an installed package.
sys.path.insert(0, str(_REPOSITORY / "src"))

from sc_neurocore.network.cortical_column import POPULATIONS, CorticalColumn

#: Firing rates of Potjans and Diesmann (2014), Table 4. The measured rates are compared with them for
#: information only; they are a result of the network and no bound of this program.
POTJANS_TABLE4_HZ: dict[str, float] = {
    "L23e": 0.86,
    "L23i": 2.91,
    "L4e": 4.51,
    "L4i": 5.78,
    "L5e": 7.59,
    "L5i": 8.13,
    "L6e": 1.10,
    "L6i": 8.07,
}
#: Every backend with what it is, in the order of the measurement.
BACKENDS: dict[str, str] = {
    "python": "SciPy, one product for each matrix.",
    "rust": "The engine, one call for all stacked matrices, on the threads of Rayon.",
    "julia": "The Julia module, one call for all stacked matrices.",
    "go": "The Go library, one call for all stacked matrices, on goroutines for groups of rows.",
    "mojo": "The Mojo library, one call for all stacked matrices, on one thread.",
}
#: The exit code of a run in which a backend differs from SciPy.
DIFFERENCE = 4
_SOURCES = (
    "benchmarks/bench_cortical_column.py",
    "src/sc_neurocore/network/cortical_column.py",
    "src/sc_neurocore/network/_cortical_column_backends.py",
    "src/sc_neurocore/network/_cortical_column_connectivity.py",
    "src/sc_neurocore/network/_cortical_column_parameters.py",
    "src/sc_neurocore/accel/go/cortical_column/cortical_column.go",
    "src/sc_neurocore/accel/julia/network/cortical_column.jl",
    "src/sc_neurocore/accel/mojo/kernels/cortical_column.mojo",
)


@dataclass(frozen=True)
class Workload:
    """One size and length of the simulation.

    Attributes
    ----------
    scale : float
        Size of the column as a part of the full model.
    scale_correction : bool
        Whether every cell keeps its full-scale number of synapses.
    duration_ms : float
        Simulated time in milliseconds.
    burn_in_ms : float
        Time before the firing rates are counted.
    delay_distribution : bool
        Whether every connection has its own delay. Only then is there something to stack.
    """

    scale: float
    scale_correction: bool
    duration_ms: float
    burn_in_ms: float
    delay_distribution: bool


#: The workloads. The two at the scale 0.02 need a few seconds.
WORKLOADS = (
    Workload(0.02, False, 100.0, 20.0, False),
    Workload(0.02, False, 100.0, 20.0, True),
    Workload(0.05, True, 300.0, 100.0, False),
    Workload(0.10, True, 600.0, 200.0, False),
    Workload(0.10, True, 600.0, 200.0, True),
)
_DT_MS = 0.1
_SEED = 42


def measure(backend: str, workload: Workload) -> dict[str, Any]:
    """Build and simulate one column and measure both.

    Parameters
    ----------
    backend : str
        A name in :data:`BACKENDS`. A backend that the host does not have is refused with a
        :class:`RuntimeError` that says why.
    workload : Workload
        What is simulated.

    Returns
    -------
    dict[str, Any]
        The settings, the sizes, both times and the firing rates.
    """
    start = time.perf_counter()
    column = CorticalColumn(
        scale=workload.scale,
        scale_correction=workload.scale_correction,
        seed=_SEED,
        delay_distribution=workload.delay_distribution,
        use_block_csr=workload.delay_distribution,
        backend=backend,
    )
    built = time.perf_counter()
    rasters = column.simulate(duration_ms=workload.duration_ms, dt=_DT_MS)
    simulated = time.perf_counter()
    rates = column.population_rates(rasters, dt=_DT_MS, burn_in_ms=workload.burn_in_ms)
    return {
        "backend": column.active_backend,
        "scale": workload.scale,
        "scale_correction": workload.scale_correction,
        "delay_distribution": workload.delay_distribution,
        "duration_ms": workload.duration_ms,
        "dt": _DT_MS,
        "burn_in_ms": workload.burn_in_ms,
        "seed": _SEED,
        "n_total": column.n_total,
        "sizes": dict(column.sizes),
        "build_seconds": built - start,
        "simulate_seconds": simulated - built,
        "per_step_ms": (simulated - built) * 1e3 / rasters[POPULATIONS[0]].shape[0],
        "rates_hz": rates,
        "potjans_table4_hz": POTJANS_TABLE4_HZ,
        "rate_ratio_to_table4": {name: rates[name] / POTJANS_TABLE4_HZ[name] for name in rates},
    }


def measure_backend(
    backend: str, workloads: Sequence[Workload]
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    """Measure the workloads that a backend computes.

    Parameters
    ----------
    backend : str
        A name in :data:`BACKENDS`.
    workloads : Sequence[Workload]
        The workloads of this run. A native backend is measured on those with stacked matrices.

    Returns
    -------
    tuple[dict[str, str], list[dict[str, Any]]]
        Whether the backend was measured or is absent, with the reason, and one entry for each run.
    """
    runs = []
    for workload in workloads:
        if backend != "python" and not workload.delay_distribution:
            continue
        print(f"{backend}: {workload}", flush=True)
        try:
            run = measure(backend, workload)
        except RuntimeError as absence:
            print(f"  absent: {absence}", flush=True)
            return {"status": "absent", "notes": BACKENDS[backend], "reason": str(absence)}, []
        print(
            f"  build {run['build_seconds']:.2f} s, simulation {run['simulate_seconds']:.2f} s, "
            f"step {run['per_step_ms']:.2f} ms",
            flush=True,
        )
        runs.append(run)
    return {"status": "measured", "notes": BACKENDS[backend]}, runs


def differences(runs: Sequence[dict[str, Any]]) -> list[str]:
    """Name every run whose firing rates are not those of SciPy.

    Parameters
    ----------
    runs : Sequence[dict[str, Any]]
        The entries of all backends.

    Returns
    -------
    list[str]
        One sentence for each native run that differs.
    """

    def workload_of(run: dict[str, Any]) -> tuple[float, bool]:
        """Return what tells the workloads apart."""
        return run["scale"], run["delay_distribution"]

    reference = {workload_of(run): run["rates_hz"] for run in runs if run["backend"] == "python"}
    return [
        f"{run['backend']} at the scale {run['scale']} has other firing rates than SciPy"
        for run in runs
        if run["rates_hz"] != reference[workload_of(run)]
    ]


def main(arguments: Sequence[str] | None = None) -> int:
    """Measure every backend and write the record.

    Parameters
    ----------
    arguments : Sequence[str] | None, default=None
        The command line without the name of the program; ``None`` takes that of the process.

    Returns
    -------
    int
        0, or :data:`DIFFERENCE` when a native backend computed another network activity.
    """
    parser = argparse.ArgumentParser(description="Measure the backends of the cortical column.")
    parser.add_argument(
        "--output",
        type=Path,
        default=_REPOSITORY / "benchmarks" / "results" / "bench_cortical_column.json",
        help="the record to write",
    )
    parser.add_argument(
        "--largest-scale",
        type=float,
        default=WORKLOADS[-1].scale,
        help="leave out the workloads above this scale; 0.02 keeps two that need a few seconds",
    )
    options = parser.parse_args(arguments)
    workloads = [workload for workload in WORKLOADS if workload.scale <= options.largest_scale]
    if not workloads:
        parser.error(f"the smallest workload has the scale {WORKLOADS[0].scale}")

    backends: dict[str, dict[str, str]] = {}
    runs: list[dict[str, Any]] = []
    for backend in BACKENDS:
        backends[backend], measured = measure_backend(backend, workloads)
        runs.extend(measured)
    different = differences(runs)
    if different:
        print("\n".join(different), file=sys.stderr)
        return DIFFERENCE
    record = {
        "schema_version": 2,
        "host": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
        "module": "sc_neurocore.network.cortical_column.CorticalColumn",
        "publication_reference": (
            "Potjans & Diesmann (2014) Cerebral Cortex 24(3):785-806, "
            "DOI 10.1093/cercor/bhs358 — Table 4 firing rates."
        ),
        "source_sha256": {
            name: hashlib.sha256((_REPOSITORY / name).read_bytes()).hexdigest() for name in _SOURCES
        },
        "backends": backends,
        "runs": runs,
    }
    options.output.parent.mkdir(parents=True, exist_ok=True)
    options.output.write_text(
        json.dumps(record, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"wrote {options.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
