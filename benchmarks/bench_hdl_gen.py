# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — hdl_gen microbenchmark harness

"""Time Verilog and SPICE generation and synthesis of the safety monitor."""

from __future__ import annotations

import argparse
from collections.abc import Callable
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from benchmarks._benchmark_context import load_average
from benchmarks._hdl_synthesis import measure_yosys, source_hashes, synthesis_context
from sc_neurocore.hdl_gen import SpiceGenerator, VerilogGenerator
from tools.json_sidecar import write_with_sidecar

REPO_ROOT = Path(__file__).resolve().parents[1]


def _ns_per_call(fn: Callable[[], object], iters: int) -> float:
    """Measure mean elapsed nanoseconds per call of a generator."""
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    t1 = time.perf_counter()
    return (t1 - t0) * 1e9 / iters


def main() -> int:
    """Measure generator calls and write timings and the Yosys status as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--json", type=Path, default=REPO_ROOT / "benchmarks" / "results" / "bench_hdl_gen.json"
    )
    args = parser.parse_args()
    load_before = load_average()
    results: dict[str, dict[str, float]] = {}

    gen = VerilogGenerator(module_name="my_sc_net_top")
    gen.add_layer("Dense", "l1", {"n_neurons": 32})
    gen.add_layer("Dense", "l2", {"n_neurons": 32})
    gen.add_layer("Dense", "l3", {"n_neurons": 10})
    results["verilog_generate_3layer"] = {
        "ns_per_call": _ns_per_call(gen.generate, 10_000),
    }

    W16 = np.random.default_rng(7).random((16, 16))

    def _spice_16() -> None:
        """Generate one 16 by 16 crossbar in a temporary file."""
        with tempfile.NamedTemporaryFile(suffix=".sp", delete_on_close=False) as tmp:
            tmp.close()
            SpiceGenerator.generate_crossbar(W16, tmp.name)

    results["spice_generate_crossbar_16x16"] = {
        "ns_per_call": _ns_per_call(_spice_16, 500),
    }

    W64 = np.random.default_rng(7).random((64, 64))

    def _spice_64() -> None:
        """Generate one 64 by 64 crossbar in a temporary file."""
        with tempfile.NamedTemporaryFile(suffix=".sp", delete_on_close=False) as tmp:
            tmp.close()
            SpiceGenerator.generate_crossbar(W64, tmp.name)

    results["spice_generate_crossbar_64x64"] = {
        "ns_per_call": _ns_per_call(_spice_64, 100),
    }

    monitor = REPO_ROOT / "src/sc_neurocore/hdl_gen/safety/safety_monitor.sv"
    synthesis = measure_yosys(
        f"read_verilog -sv {monitor.relative_to(REPO_ROOT).as_posix()}; "
        "hierarchy -top neuro_safe_monitor; synth; stat"
    )
    elapsed = synthesis["elapsed_ns"]
    status = synthesis["exit_code"]
    if isinstance(elapsed, int) and elapsed > 0 and isinstance(status, int):
        results["yosys_synth_safety_monitor"] = {
            "ns_per_call": float(elapsed),
            "exit_code": float(status),
        }

    print(f"\n{'Operation':<38} {'ns/call':>14} {'ops/s':>14}")
    print("-" * 70)
    for op, m in results.items():
        ns = m["ns_per_call"]
        ops = 1e9 / ns
        print(f"{op:<38} {ns:>14.1f} {ops:>14.2f}")

    args.json.parent.mkdir(parents=True, exist_ok=True)
    report = {
        **results,
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_hashes": source_hashes(
            Path(__file__),
            monitor,
            REPO_ROOT / "src/sc_neurocore/hdl_gen/verilog_generator.py",
            REPO_ROOT / "src/sc_neurocore/hdl_gen/spice_generator.py",
        ),
        "host_context": synthesis_context(load_before),
        "hardware_measurement_claimed": False,
        "benchmark_isolation_mode": "non-isolated-shared-host",
        "yosys": synthesis,
    }
    write_with_sidecar(
        args.json,
        json.dumps(report, indent=2) + "\n",
        "HDL generator timings and safety monitor synthesis",
    )
    print(f"\nResults written to {args.json}")
    return int(bool(synthesis["available"]) and status != 0)


if __name__ == "__main__":
    raise SystemExit(main())
