# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — ADC-to-spike quantiser benchmark

"""Benchmark the ADC-to-spike quantiser reference, formal proof, and Yosys synthesis."""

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
from tools.adc_to_spike_reference import ADCSpikeConfig, ADCToSpikeReference
from tools.json_sidecar import write_with_sidecar

REPO_ROOT = Path(__file__).resolve().parents[1]
HDL = REPO_ROOT / "hdl" / "sensors" / "adc_to_spike_quantiser.v"
FORMAL = REPO_ROOT / "hdl" / "formal" / "sensors" / "adc_to_spike_quantiser.sby"


def run(samples: int, repeats: int) -> dict[str, Any]:
    """Execute the Python reference timing, SymbiYosys proof, and Yosys cell census.

    Parameters
    ----------
    samples : int
        Number of input ADC samples per waveform pass.
    repeats : int
        Number of timing passes over the synthetic waveform.

    Returns
    -------
    dict of str to Any
        JSON-serialisable benchmark report dictionary.

    Raises
    ------
    ValueError
        The numbers of samples and repeats must be positive.
    """
    if min(samples, repeats) <= 0:
        raise ValueError("samples and repeats must be positive")
    load_before = load_average()
    cfg = ADCSpikeConfig(decimation=8, threshold_q=256, base_address=32, negative_offset=1)
    waveform = [((index * 73) % 2048) - 1024 for index in range(samples)]
    spike_total = 0
    timings: list[float] = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        ref = ADCToSpikeReference(cfg)
        ref.run(sample & 0xFFFF for sample in waveform)
        spike_total += ref.spike_count
        timings.append((time.perf_counter_ns() - start) / samples)
    formal = measure_proof(FORMAL, multiple_tasks=True)
    source = HDL.relative_to(REPO_ROOT).as_posix()
    yosys = measure_yosys(f"read_verilog -sv {source}; synth -top adc_to_spike_quantiser; stat")
    host_context = synthesis_context(load_before)
    return {
        "benchmark": "adc_to_spike_quantiser_contract",
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "language": "Python+SystemVerilog",
        "language_surfaces": ["Python", "SystemVerilog"],
        "benchmark_isolation_mode": "non-isolated-shared-host",
        "hardware_measurement_claimed": False,
        "samples": samples,
        "repeats": repeats,
        "total_samples": samples * repeats,
        "source_hashes": source_hashes(
            Path(__file__),
            REPO_ROOT / "tools/adc_to_spike_reference.py",
            FORMAL,
            FORMAL.with_name("adc_to_spike_quantiser_formal.v"),
            HDL,
        ),
        "total_spikes": spike_total,
        "median_ns_per_sample": statistics.median(timings),
        "formal": formal,
        "yosys": yosys,
        "host_context": host_context,
    }


def main() -> None:
    """Parse CLI options, run the ADC-to-spike benchmark, and write JSON output."""
    parser = argparse.ArgumentParser(
        description="Benchmark the ADC-to-spike quantiser reference and HDL evidence."
    )
    parser.add_argument("--samples", type=int, default=4096)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.samples, args.repeats)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    write_with_sidecar(
        args.json,
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        "ADC conversion and spike counts",
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
