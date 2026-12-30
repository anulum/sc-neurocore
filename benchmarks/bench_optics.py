# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — optics subsystem microbenchmark harness

"""Compare the two waveguide analyzers and time a two-dimensional field simulation.

With a compatible engine, this script measures the Rust and Python implementations
on the same inputs. Without it, the report contains only Python and the field
simulation. See the optics API guide for the workload and interpretation.
"""

import json
import os
import random
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(SCRIPT_DIR, "..", "src"))


def _measure_crosstalk() -> dict[str, dict[str, float]]:
    """Time one bank and one batch using the backend that answers each call.

    Returns
    -------
    dict[str, dict[str, float]]
        Average bank latency and best batch latency, keyed by the reported backend.
    """
    from sc_neurocore.optics.photonic_emitter import CrosstalkModel

    model = CrosstalkModel()
    count = 1000
    bank = model.analyze_bank(100, 200.0, 10.0)
    for _ in range(9):
        model.analyze_bank(100, 200.0, 10.0)
    start = time.perf_counter()
    for _ in range(count):
        model.analyze_bank(100, 200.0, 10.0)
    elapsed = time.perf_counter() - start

    rng = random.Random(42)
    pairs = [(i, i + 1) for i in range(5000)]
    gaps = [rng.uniform(100, 600) for _ in pairs]
    lengths = [rng.uniform(5, 50) for _ in pairs]
    batch_backend = model.analyze_pairs(pairs, gaps, lengths)["backend"]
    for _ in range(2):
        model.analyze_pairs(pairs, gaps, lengths)
    times = []
    for _ in range(5):
        start = time.perf_counter()
        model.analyze_pairs(pairs, gaps, lengths)
        times.append(time.perf_counter() - start)

    return {
        f"analyze_bank_{bank['backend']}": {
            "calls_per_s": count / elapsed,
            "ns_per_call": elapsed * 1e9 / count,
        },
        f"analyze_pairs_{batch_backend}": {"wall_ms_best_of_5": min(times) * 1000},
    }


def main() -> int:
    """Write the optics timings and compare only backends that ran.

    Returns
    -------
    int
        Zero after writing the results to the benchmark directory.
    """
    import sc_neurocore.optics.photonic_emitter as optics

    results = _measure_crosstalk()
    if "analyze_bank_rust" in results and "analyze_pairs_rust" in results:
        enabled = optics._HAS_RUST_PH
        try:
            optics._HAS_RUST_PH = False
            results.update(_measure_crosstalk())
        finally:
            optics._HAS_RUST_PH = enabled
        results["analyze_bank_speedup"] = {
            "rust_over_python": results["analyze_bank_rust"]["calls_per_s"]
            / results["analyze_bank_python"]["calls_per_s"]
        }
        results["analyze_pairs_speedup"] = {
            "rust_over_python": results["analyze_pairs_python"]["wall_ms_best_of_5"]
            / results["analyze_pairs_rust"]["wall_ms_best_of_5"]
        }

    s = optics.FDTD2DSolver(nx=200, ny=100, pml_layers=12)
    s.set_waveguide(y_center=50, width_cells=10, refractive_index=3.48)
    s.inject_source(x=50, y=50, wavelength_nm=1550.0, amplitude=1.0, sigma_cells=8)
    s.step(50)
    t0 = time.perf_counter()
    s.step(500)
    dt = time.perf_counter() - t0
    cells = 200 * 100 * 500
    results["fdtd2d_200x100_500steps"] = {
        "wall_ms": dt * 1000,
        "mcell_steps_per_s": cells / dt / 1e6,
        "field_energy": s.field_energy(),
    }

    print(f"\n{'Benchmark':<34} {'Value':>22}")
    print("-" * 58)
    for backend in ("rust", "python"):
        if bank := results.get(f"analyze_bank_{backend}"):
            print(f"{'analyze_bank ' + backend:<34} {bank['calls_per_s']:>16.0f} calls/s")
        if pairs := results.get(f"analyze_pairs_{backend}"):
            print(f"{'analyze_pairs ' + backend:<34} {pairs['wall_ms_best_of_5']:>19.3f} ms")
    for method in ("analyze_bank", "analyze_pairs"):
        if speedup := results.get(f"{method}_speedup"):
            print(f"{method + ' speedup':<34} {speedup['rust_over_python']:>21.2f}x")
    print(f"{'fdtd2d 500 steps':<34} {dt * 1000:>16.1f} ms, {cells / dt / 1e6:.1f} Mcell-steps/s")

    out_dir = os.path.join(SCRIPT_DIR, "results")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "bench_optics.json")
    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(results, fh, indent=2)
        fh.write("\n")
    print(f"\nResults written to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
