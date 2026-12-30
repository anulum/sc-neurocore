#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — DCLS Q8.8 RTL benchmark evidence

"""Measure the Q8.8 reference, compare the RTL and count the synthesised cells."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys
import time
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from benchmarks._benchmark_context import load_average
from benchmarks._hdl_synthesis import measure_proof, measure_yosys, source_hashes, synthesis_context
from tools.cosim_dcls_q88_vs_pytorch import dcls_q88_reference, run_deterministic_suite
from tools.json_sidecar import write_with_sidecar

REPO_ROOT = Path(__file__).resolve().parents[1]

HDL_FILES = [
    REPO_ROOT / "hdl" / "sc_dcls_axonal_delay.v",
    REPO_ROOT / "hdl" / "sc_dcls_tent_kernel.v",
    REPO_ROOT / "hdl" / "sc_dcls_layer_core.v",
]
FORMAL = REPO_ROOT / "hdl" / "formal" / "sc_dcls_layer_core.sby"


def _spike_window(index: int, taps: int) -> list[int]:
    return [1 if ((index + tap * 3) % 7) in (0, 1, 4) else 0 for tap in range(taps)]


def run(samples: int, repeats: int, taps: int) -> dict[str, Any]:
    """Run the fixed-point delay benchmark and its hardware checks.

    Parameters
    ----------
    samples : int
        Inputs per timing pass.
    repeats : int
        Number of passes over the same inputs.
    taps : int
        Number of taps in each input window.

    Returns
    -------
    dict[str, Any]
        Reference timing, numerical checks, formal result and cell count.

    Raises
    ------
    ValueError
        The numbers of samples, repeats and taps must be positive.
    """
    if min(samples, repeats, taps) <= 0:
        raise ValueError("samples, repeats and taps must be positive")
    load_before = load_average()
    weights_q88 = [((tap * 73 + 19) % 513) - 256 for tap in range(taps)]
    centre_q88 = min(32767, max(-32768, (taps // 2) << 8))
    sigma_q88 = min(32767, max(256, taps << 8))
    checksum = 0
    overflow_count = 0
    active_tap_total = 0
    timings: list[float] = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        for sample in range(samples):
            result = dcls_q88_reference(
                _spike_window(sample, taps), weights_q88, centre_q88, sigma_q88
            )
            checksum ^= int(result["accumulator_q16_16"])
            overflow_count += int(bool(result["overflow"]))
            active_tap_total += int(result["active_tap_count"])
        timings.append((time.perf_counter_ns() - start) / samples)
    cosim = run_deterministic_suite(require_torch=False)
    formal = measure_proof(FORMAL)
    files = " ".join(path.relative_to(REPO_ROOT).as_posix() for path in HDL_FILES)
    yosys = measure_yosys(f"read_verilog -sv {files}; synth -top sc_dcls_layer_core; stat")
    host_context = synthesis_context(load_before)
    return {
        "benchmark": "dcls_q88_rtl_contract",
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "language": "Python+PyTorch+SystemVerilog",
        "language_surfaces": ["Python", "PyTorch", "SystemVerilog"],
        "benchmark_isolation_mode": "non-isolated-shared-host",
        "hardware_measurement_claimed": False,
        "samples": samples,
        "repeats": repeats,
        "taps": taps,
        "total_samples": samples * repeats,
        "source_hashes": source_hashes(
            Path(__file__),
            REPO_ROOT / "tools/cosim_dcls_q88_vs_pytorch.py",
            FORMAL,
            FORMAL.with_name("sc_dcls_layer_core_formal.v"),
            *HDL_FILES,
        ),
        "median_ns_per_sample": statistics.median(timings),
        "checksum": checksum,
        "overflow_count": overflow_count,
        "active_tap_total": active_tap_total,
        "cosim": cosim,
        "formal": formal,
        "yosys": yosys,
        "host_context": host_context,
    }


def main() -> None:
    """Write the benchmark results to the requested JSON file."""
    parser = argparse.ArgumentParser(
        description="Benchmark the DCLS Q8.8 reference and RTL evidence."
    )
    parser.add_argument("--samples", type=int, default=4096)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--taps", type=int, default=16)
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.samples, args.repeats, args.taps)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    write_with_sidecar(
        args.json,
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        "the DCLS fixed-point reference and RTL",
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
