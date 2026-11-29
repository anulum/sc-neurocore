# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Lapicque five-backend benchmark contract tests

"""Production-path tests for the controlled Lapicque benchmark harness."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest

from benchmarks import bench_model_lapicque as benchmark
from tools.benchmark_evidence_gate import committed_source_hash_failures
from sc_neurocore.accel import lapicque as backends


def test_real_benchmark_writes_complete_parity_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise every measured backend through the real simulation API."""
    monkeypatch.setattr(benchmark, "N_STEPS", 3)
    monkeypatch.setattr(benchmark, "N_REPEATS", 1)
    output = tmp_path / "lapicque.json"

    assert benchmark.main(["--json", str(output), "--allow-unpinned"]) == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "sc-neurocore.polyglot-benchmark.v1"
    assert payload["kernel"] == "lapicque_1907_exact_polarization_complete_packet"
    assert payload["workload"]["n_steps"] == 3
    assert set(payload["measured_order"]) == {"python", "rust", "julia", "go", "mojo"}
    assert all(row["event_vector_matches_python"] for row in payload["backends"].values())
    assert set(payload["backends"]["python"]["final_state"]) == {"v", "excited"}
    assert payload["workload"]["source_voltage"] == 22.0


def test_source_hashes_cover_declared_implementation_surfaces() -> None:
    """Pin every declared source digest to the live file bytes."""
    hashes = benchmark._source_hashes()
    for relative in benchmark.SOURCE_PATHS:
        expected = hashlib.sha256((benchmark.REPOSITORY / relative).read_bytes()).hexdigest()
        assert hashes[relative] == expected
        assert len(expected) == 64


def test_committed_evidence_matches_live_sources_and_full_parity() -> None:
    """Reject stale or partial five-runtime evidence in the committed record."""
    path = benchmark.REPOSITORY / "benchmarks/results/bench_lapicque.json"
    payload = json.loads(path.read_text(encoding="utf-8"))

    manifest = benchmark.REPOSITORY / "benchmarks/benchmark_regression_gates.json"
    gates = json.loads(manifest.read_text(encoding="utf-8"))["gates"]
    gate = next(
        item for item in gates if item["id"] == "lapicque-exact-flow-multibackend-local-regression"
    )
    assert gate["source_hashes"] == {
        relative: f"source_hashes.{relative}" for relative in benchmark.SOURCE_PATHS
    }

    assert committed_source_hash_failures(path, repo_root=benchmark.REPOSITORY) == []
    contract = benchmark.REPOSITORY / "engine/src/neuron/lapicque/contract.rs"
    assert payload["source_hashes"][contract.relative_to(benchmark.REPOSITORY).as_posix()] == (
        hashlib.sha256(contract.read_bytes()).hexdigest()
    )
    assert payload["workload"]["n_steps"] == benchmark.N_STEPS
    assert payload["workload"]["repeats"] == benchmark.N_REPEATS
    assert set(payload["backends"]) == set(benchmark.BACKENDS)
    assert set(payload["measured_order"]) == set(benchmark.BACKENDS)
    for backend in benchmark.BACKENDS:
        row = payload["backends"][backend]
        assert row["available"] is True
        assert row["used"] is True
        assert row["event_vector_matches_python"] is True
        assert row["event_count"] == payload["backends"]["python"]["event_count"]
        assert row["parity_max_abs_diff"] <= benchmark.TRACE_ATOL


def test_unpinned_run_is_rejected_before_measurement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Require explicit acknowledgement for multi-CPU affinity."""
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0, 1})
    assert benchmark.main(["--json", str(tmp_path / "unused.json")]) == 2


def test_missing_backend_is_rejected_by_default(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Refuse to publish a partial report without an explicit override."""
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0})
    monkeypatch.setattr(
        benchmark,
        "_probe_backend",
        lambda backend: (backend == "python", "missing" if backend != "python" else ""),
    )
    assert benchmark.main(["--json", str(tmp_path / "unused.json")]) == 2


def test_explicit_partial_run_records_unavailable_backend(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep unavailable-backend evidence structured when explicitly requested."""
    monkeypatch.setattr(benchmark, "BACKENDS", ("python", "mojo"))
    monkeypatch.setattr(benchmark, "N_STEPS", 1)
    monkeypatch.setattr(benchmark, "N_REPEATS", 1)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0})
    monkeypatch.setattr(
        benchmark,
        "_probe_backend",
        lambda backend: (backend == "python", "missing Mojo" if backend == "mojo" else ""),
    )
    output = tmp_path / "partial.json"

    assert benchmark.main(["--json", str(output), "--allow-unavailable-backends"]) == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["backends"]["mojo"] == {
        "available": False,
        "unavailable_reason": "missing Mojo",
        "used": False,
    }


@pytest.mark.parametrize(
    ("compiled_trace", "compiled_events", "expected"),
    [
        (np.array([0.0]), np.array([1], dtype=np.uint8), 3),
        (np.array([6.0e-15]), np.array([0], dtype=np.uint8), 4),
    ],
)
def test_parity_contract_failures_have_distinct_exit_codes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    compiled_trace: npt.NDArray[np.float64],
    compiled_events: npt.NDArray[np.uint8],
    expected: int,
) -> None:
    """Distinguish event failure from bounded-state failure."""
    monkeypatch.setattr(benchmark, "BACKENDS", ("python", "mojo"))
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0})
    monkeypatch.setattr(benchmark, "_probe_backend", lambda _backend: (True, ""))
    monkeypatch.setattr(benchmark, "_source_hashes", lambda: {})
    monkeypatch.setattr(benchmark, "_environment", lambda _load: {})

    def measured(
        backend: str,
    ) -> tuple[
        float,
        float,
        npt.NDArray[np.float64],
        npt.NDArray[np.uint8],
        tuple[float, bool],
    ]:
        if backend == "python":
            return 1.0, 1.0, np.array([0.0]), np.array([0], dtype=np.uint8), (0.0, False)
        return 0.5, 0.5, compiled_trace, compiled_events, (0.0, False)

    monkeypatch.setattr(benchmark, "_measure_backend", measured)
    assert benchmark.main(["--json", str(tmp_path / f"failure-{expected}.json")]) == expected


def test_optional_host_metadata_and_invalid_tool_are_fail_soft(tmp_path: Path) -> None:
    """Retain report generation when optional host metadata is unavailable."""
    metadata = tmp_path / "metadata"
    metadata.write_text(" powersave\n", encoding="utf-8")
    assert benchmark._read_optional(metadata) == "powersave"
    assert benchmark._read_optional(tmp_path / "missing") == "unavailable"
    assert benchmark._tool_version([]) == "unavailable"
    assert benchmark._tool_version([str(tmp_path / "not-an-executable")]) == "unavailable"


def test_cpu_and_tool_path_portable_fallbacks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cover hosts without Linux CPU metadata or PATH-installed runtimes."""

    def read_text(_path: Path, encoding: str | None = None, errors: str | None = None) -> str:
        del encoding, errors
        raise OSError("cpuinfo unavailable")

    monkeypatch.setattr(Path, "read_text", read_text)
    monkeypatch.setattr(platform, "processor", lambda: "portable-cpu")
    assert benchmark._cpu_model() == "portable-cpu"

    runtime = tmp_path / "mojo"
    runtime.touch()
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    assert benchmark._tool_path("mojo", runtime) == str(runtime)
    assert benchmark._tool_path("missing", tmp_path / "absent") is None


def test_backend_probes_report_each_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bind every backend name to its real availability probe."""
    monkeypatch.setattr(backends, "_HAS_RUST", True)
    monkeypatch.setattr(backends, "ensure_julia_loaded", lambda: False)
    monkeypatch.setattr(backends, "ensure_go_loaded", lambda: True)
    monkeypatch.setattr(backends, "ensure_mojo_loaded", lambda: False)
    assert benchmark._probe_backend("python") == (True, "")
    assert benchmark._probe_backend("rust") == (True, "")
    assert benchmark._probe_backend("julia")[0] is False
    assert benchmark._probe_backend("go") == (True, "")
    assert benchmark._probe_backend("mojo")[0] is False


def test_backend_order_requires_python_reference_first(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fail closed if a future backend ordering bypasses the golden trace."""
    monkeypatch.setattr(benchmark, "BACKENDS", ("mojo", "python"))
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0})
    monkeypatch.setattr(benchmark, "_probe_backend", lambda _backend: (True, ""))
    monkeypatch.setattr(
        benchmark,
        "_measure_backend",
        lambda _backend: (
            1.0,
            1.0,
            np.array([0.0]),
            np.array([0], dtype=np.uint8),
            (0.0, False),
        ),
    )

    with pytest.raises(RuntimeError, match="Python reference must be measured first"):
        benchmark.main(["--json", str(tmp_path / "invalid-order.json")])
