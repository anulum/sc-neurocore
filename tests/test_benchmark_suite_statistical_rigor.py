# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Benchmark suite statistical rigor and CI workflow contracts

"""Verify warmup, seeded RNG, median/IQR/CI statistics, and benchmark workflow guards."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import pytest
import yaml

import benchmarks.benchmark_suite as suite

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_yaml(relative_path: str) -> dict[str, Any]:
    return cast(
        dict[str, Any],
        yaml.safe_load((_REPO_ROOT / relative_path).read_text(encoding="utf-8")),
    )


def _workflow_events(workflow: dict[str, Any]) -> dict[str, Any]:
    raw = workflow.get("on")
    if raw is None:
        raw = cast(dict[Any, Any], workflow).get(True, {})
    return cast(dict[str, Any], raw)


def test_benchmark_workflow_enforces_regression_alerts_and_checkout_hygiene() -> None:
    """Benchmark workflow disables persisted credentials and enforces realistic regression gates."""
    workflow = _load_yaml(".github/workflows/benchmark.yml")
    jobs = cast(dict[str, dict[str, Any]], workflow["jobs"])

    for job_name, job in jobs.items():
        checkout_steps = [
            step
            for step in job["steps"]
            if isinstance(step, dict) and str(step.get("uses", "")).startswith("actions/checkout@")
        ]
        assert checkout_steps, f"{job_name} missing checkout"
        for step in checkout_steps:
            assert step.get("with", {}).get("persist-credentials") is False, job_name

    store_step = next(
        step
        for step in jobs["benchmark"]["steps"]
        if isinstance(step, dict) and step.get("name") == "Store benchmark result"
    )
    assert store_step["with"]["alert-threshold"] == "150%"
    assert store_step["with"]["fail-on-alert"] is True


def test_brunel_parity_workflow_triggers_on_core_network_and_neuron_changes() -> None:
    """Brunel parity workflow disables persisted credentials and triggers on core dynamics PRs."""
    workflow = _load_yaml(".github/workflows/brunel-parity.yml")
    events = _workflow_events(workflow)
    pr_paths = set(events["pull_request"]["paths"])

    assert "src/sc_neurocore/network/**" in pr_paths
    assert "src/sc_neurocore/neurons/**" in pr_paths
    assert "engine/src/**" in pr_paths

    checkout_steps = [
        step
        for step in workflow["jobs"]["brunel-parity"]["steps"]
        if isinstance(step, dict) and str(step.get("uses", "")).startswith("actions/checkout@")
    ]
    assert checkout_steps
    for step in checkout_steps:
        assert step.get("with", {}).get("persist-credentials") is False


def test_benchmark_suite_uses_explicit_warmup_and_multiple_repeats() -> None:
    """Timing harness executes explicit warmup calls before collecting per-repeat samples."""
    calls = 0

    def work() -> None:
        nonlocal calls
        calls += 1

    samples = suite._measure_samples(work, n_iters=4, warmup=2, repeats=5)

    assert len(samples) == 5
    assert all(sample >= 0.0 for sample in samples)
    assert calls == (2 + 5) * 4


def test_benchmark_result_computes_median_iqr_and_ci95() -> None:
    """BenchResult computes deterministic summary statistics from repeat samples."""
    result = suite.BenchResult(
        name="synthetic",
        iterations=10,
        total_sec=0.0005,
        throughput="1.00 Mstep/s",
        sample_us=(10.0, 12.0, 14.0, 16.0, 18.0),
        warmup=2,
        seed=42,
    )

    assert result.median_us == pytest.approx(14.0)
    assert result.iqr_us == pytest.approx(4.0)
    assert result.min_us == pytest.approx(10.0)
    assert result.max_us == pytest.approx(18.0)
    assert result.ci95_half_us > 0.0
    assert "median=" in str(result)
    assert "IQR=" in str(result)


def test_benchmark_suite_seeded_helpers_and_json_provenance(tmp_path: Path) -> None:
    """Core benchmarks accept explicit seeds/warmup/repeats and emit statistical JSON provenance."""
    results = [
        suite.bench_pack_1d(256, n_iters=2, warmup=1, repeats=3, seed=123),
        suite.bench_vec_and(16, n_iters=2, warmup=1, repeats=3, seed=123),
        suite.bench_popcount(16, n_iters=2, warmup=1, repeats=3, seed=123),
        suite.bench_lfsr(10, warmup=1, repeats=3),
        suite.bench_encoder(10, warmup=1, repeats=3),
        suite.bench_lif(10, warmup=1, repeats=3),
    ]
    for res in results:
        assert len(res.sample_us) == 3
        assert res.median_us >= 0.0
        assert res.iqr_us >= 0.0

    json_path = tmp_path / "out.json"
    md_path = tmp_path / "out.md"
    suite.write_json(results, str(json_path), seed=123, warmup=1, repeats=3)
    suite.write_markdown(results, str(md_path), seed=123, warmup=1, repeats=3)

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(payload) == len(results)
    first = payload[0]
    for key in (
        "name",
        "unit",
        "value",
        "median_us",
        "avg_us",
        "iqr_us",
        "ci95_half_us",
        "min_us",
        "max_us",
        "repeats",
        "warmup",
        "seed",
        "python_version",
        "numpy_version",
        "platform",
    ):
        assert key in first
    assert first["repeats"] == 3
    assert first["warmup"] == 1
    assert first["seed"] == 123

    md_text = md_path.read_text(encoding="utf-8")
    assert "Median Latency" in md_text
    assert "IQR" in md_text
    assert "Seed: 123" in md_text


def test_benchmark_suite_rejects_unseeded_global_numpy_random_calls() -> None:
    """Benchmark source avoids global unseeded np.random.* calls."""
    source = (_REPO_ROOT / "benchmarks" / "benchmark_suite.py").read_text(encoding="utf-8")
    assert "np.random.randint" not in source
    assert "np.random.uniform" not in source


def test_measure_samples_rejects_invalid_bounds() -> None:
    """Invalid iteration, warmup, or repeat counts fail closed with ValueError."""
    with pytest.raises(ValueError, match="n_iters"):
        suite._measure_samples(lambda: None, n_iters=0, warmup=1, repeats=3)
    with pytest.raises(ValueError, match="warmup"):
        suite._measure_samples(lambda: None, n_iters=1, warmup=-1, repeats=3)
    with pytest.raises(ValueError, match="repeats"):
        suite._measure_samples(lambda: None, n_iters=1, warmup=0, repeats=0)
