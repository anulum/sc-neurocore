# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Compiler timing regression tests

"""Exercise the public evidence gate against actual compiler benchmark records."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tools.benchmark_evidence_gate import evaluate_benchmark_evidence_gate

_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "gate_id",
    [
        "equation-ir-call-domain-analysis",
        "equation-ir-initial-and-held-state",
        "compound-ir-public-compile",
    ],
)
def test_retained_compiler_timings(tmp_path: Path, gate_id: str) -> None:
    """Keep all real cases and change one observation at a time, isolating timing from Git provenance."""
    manifest = json.loads((_ROOT / "benchmarks/benchmark_regression_gates.json").read_text())
    gate = next(g for g in manifest["gates"] if g["id"] == gate_id)
    original = (_ROOT / gate["artefact"]).read_text()
    gate.pop("source_hashes")
    gate["artefact"] = "record.json"
    manifest["gates"] = [gate]
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))

    def check(record: dict[str, Any], reason: str | None = None) -> None:
        """Read a fresh JSON report through the public gate and verify its diagnostic."""
        (tmp_path / "record.json").write_text(json.dumps(record))
        report = evaluate_benchmark_evidence_gate(
            manifest_path=path, output_path=tmp_path / "report.json", repo_root=tmp_path
        )
        assert report["passed"] is (reason is None)
        if reason:
            assert reason in {failure["reason"] for failure in report["failures"]}

    data = json.loads(original)
    check(data)
    rust = "repeats" in data
    metric = "median_ns" if rust else "median_ms"
    count = "repeats" if rust else "samples_per_case"
    case = next(iter(data["cases"].values()))
    samples = case.pop("samples_ns")
    check(data, "compiler_sample_count_mismatch")
    case["samples_ns"] = samples[:-1]
    check(data, "compiler_sample_count_mismatch")
    case["samples_ns"] = samples[::-1]
    check(data)
    for invalid in [False, True, None, "1", -1, 0, float("nan"), float("inf"), 10**400]:
        case["samples_ns"] = [invalid, *samples[1:]]
        check(data, "invalid_compiler_duration")
    if not rust:
        case["samples_ns"] = [1.5, *samples[1:]]
        check(data, "invalid_compiler_duration")
    case["samples_ns"] = samples
    case[metric] *= 1000
    check(data, "compiler_median_mismatch")
    case[metric] = 10**400
    check(data, "required_metric_is_not_finite_number")
    data = json.loads(original)
    data[count] = float(data[count])
    check(data, "invalid_compiler_sample_count")
    data = json.loads(original)
    data["cases"]["unexpected"] = case
    check(data, "compiler_case_set_mismatch")
    data["cases"] = {}
    check(data, "compiler_case_set_mismatch")
