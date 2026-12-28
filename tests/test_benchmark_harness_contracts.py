# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for benchmark harness contracts

"""Contracts for benchmark harness metadata and bounded CLI outputs."""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
from tools.host_limits import time_limit


@pytest.mark.parametrize(
    ("module_name", "benchmark_name"),
    [
        ("bench_model_de_schutter_purkinje", "BenchmarkDeSchutterPurkinjeRK4"),
        ("bench_model_dendritic_nmda", "BenchmarkDendriticNMDARK4"),
        ("bench_model_durstewitz_dopamine", "BenchmarkDurstewitzRK4"),
        ("bench_model_golomb_fs", "BenchmarkGolombFSRK4"),
        ("bench_model_hay_l5", "BenchmarkHayL5RK4"),
        ("bench_model_hill_tononi", "BenchmarkHillTononiRK4"),
        ("bench_model_martinotti_neuron", "BenchmarkMartinottiRK4"),
        ("bench_model_multicompartment_mcn", "BenchmarkMulticompartmentMCNRK4"),
        ("bench_model_nlif", "BenchmarkNonlinearLIFRK4"),
        ("bench_model_pospischil", "BenchmarkPospischilRK4"),
        ("bench_model_pv_fast_spiking_neuron", "BenchmarkPVFastSpikingRK4"),
        ("bench_model_sfa", "BenchmarkSFARK4"),
        ("bench_model_mat", "BenchmarkMATSource"),
        ("bench_model_spike_response", "BenchmarkSpikeResponseKernel"),
        ("bench_model_spinnaker_lif", "BenchmarkSpiNNakerLIFExactFlow"),
        ("bench_model_srm0", "BenchmarkSRM0ExactFlow"),
        ("bench_model_sst_neuron", "BenchmarkSSTRK4"),
        ("bench_model_upper_motor_neuron", "BenchmarkUpperMotorExpEuler"),
        ("bench_model_vip_neuron", "BenchmarkVIPRK4"),
    ],
)
def test_go_benchmark_parser_accepts_optional_cpu_suffix(
    module_name: str, benchmark_name: str
) -> None:
    """Accept Go benchmark names with or without a GOMAXPROCS suffix."""
    sys.path.insert(0, "benchmarks")
    try:
        benchmark_module = importlib.import_module(module_name)
    finally:
        sys.path.pop(0)

    for emitted_name in (benchmark_name, f"{benchmark_name}-12"):
        match = benchmark_module.GO_BENCH_RE.match(
            f"{emitted_name}\t  200000\t  73.90 ns/op\t  4563 spikes"
        )
        assert match is not None
        assert match.group(1) == "73.90"


def test_cross_framework_harness_reports_missing_dependency_versions() -> None:
    """Report an absent dependency without dropping its version key."""
    sys.path.insert(0, "benchmarks")
    try:
        cross_framework_benchmark = importlib.import_module("cross_framework_benchmark")

        versions = cross_framework_benchmark.dependency_versions(
            ("definitely-missing-sc-neurocore-dependency",)
        )

        assert versions["definitely-missing-sc-neurocore-dependency"] is None
    finally:
        sys.path.pop(0)


def test_cross_framework_harness_records_opt_in_framework_rows(tmp_path: Path) -> None:
    """Select both optional runners and a locally executable NumPy baseline."""
    out = tmp_path / "cross_framework.json"
    subprocess.run(
        [
            sys.executable,
            "benchmarks/cross_framework_benchmark.py",
            "--scales",
            "5",
            "--skip-standalone",
            "--frameworks",
            "sc_numpy",
            "nest",
            "spikingjelly",
            "--json",
            str(out),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=time_limit(120),
    )
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert {"nest", "spikingjelly"} <= payload["dependency_versions"].keys()
    rows = payload["results"]
    assert [(r["framework"], r["mode"]) for r in rows] == [
        ("SC-NeuroCore", "NumPy"),
        ("NEST", "iaf_psc_delta"),
        ("SpikingJelly", "PyTorch CPU"),
    ]
    assert rows[0]["error"] is None
    for row in rows:
        assert isinstance(row["n_neurons"], int)
        assert row["n_neurons"] == 5


def test_fpga_deploy_lists_supported_parts() -> None:
    """List FPGA parts from multiple vendors through the deployment CLI."""
    result = subprocess.run(
        [sys.executable, "tools/fpga_deploy.py", "--list-parts"],
        capture_output=True,
        text=True,
        timeout=time_limit(10),
    )

    assert result.returncode == 0
    assert "xc7a35t" in result.stdout
    assert "Cyclone" in result.stdout


def test_fpga_deploy_emit_verilog_creates_rtl_directory(tmp_path: Path) -> None:
    """Emit Verilog modules under the explicitly selected output directory."""
    out_dir = tmp_path / "rtl_test"

    result = subprocess.run(
        [sys.executable, "tools/fpga_deploy.py", "--emit-verilog", "--out", str(out_dir)],
        capture_output=True,
        text=True,
        timeout=time_limit(10),
    )

    assert result.returncode == 0
    rtl_dir = out_dir / "rtl"
    assert rtl_dir.exists()
    assert any(rtl_dir.glob("*.v"))
