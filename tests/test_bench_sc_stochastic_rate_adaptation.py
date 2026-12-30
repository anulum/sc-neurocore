# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the SC stochastic rate adaptation benchmark record

"""Evidence contract for the controlled SC stochastic adaptation benchmark."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from benchmarks import bench_model_sc_stochastic_rate_adaptation as benchmark
from sc_neurocore.accel.sc_stochastic_rate_adaptation import (
    PARITY_ATOL,
    backend_available,
    simulate_sc_stochastic_rate_adaptation,
)
from tests.studio_reduced_interpreter import reduced_interpreter
from tools.benchmark_evidence_gate import committed_source_hash_failures
from tools.host_limits import time_limit


def test_committed_record_is_source_bound_and_has_five_parity_lanes() -> None:
    """Bind the historical record to its measured sources and parity evidence."""
    artifact = benchmark.ROOT / "benchmarks/results/bench_sc_stochastic_rate_adaptation.json"
    record = json.loads(artifact.read_text(encoding="utf-8"))
    assert set(record["source_hashes"]) == (
        set(benchmark.SOURCE_FILES) | set(benchmark.BINARY_FILES) | {"rust_binary"}
    )
    assert not committed_source_hash_failures(
        artifact,
        repo_root=benchmark.ROOT,
        source_hash_paths={
            path: f"source_hashes.{key}" for key, path in benchmark.SOURCE_FILES.items()
        },
    )
    for key in (*benchmark.BINARY_FILES, "rust_binary"):
        digest = record["source_hashes"][key]
        assert isinstance(digest, str) and len(digest) == 64
        assert all(char in "0123456789abcdef" for char in digest)
    assert record["steps"] == benchmark.STEPS
    assert record["repeats"] == benchmark.REPEATS
    assert set(record["backend_summary"]) == set(benchmark.BACKENDS)
    events = {row["events"] for row in record["backend_summary"].values()}
    assert len(events) == 1
    assert len(record["event_trace_sha256"]) == 64
    for backend, row in record["backend_summary"].items():
        assert row["median_ns"] > 0
        assert row["max_adaptation_error"] <= PARITY_ATOL[backend]


def _start(
    report: Path, *options: str, interpreter: str = sys.executable, pinned: bool = True
) -> subprocess.CompletedProcess[str]:
    """Start the program of the checkout as its user does, bound to one processor unless the test leaves that out."""
    processor = str(min(os.sched_getaffinity(0)))
    binding = ["taskset", "--cpu-list", processor] if pinned else []
    program = str(benchmark.ROOT / "benchmarks/bench_model_sc_stochastic_rate_adaptation.py")
    folders = [str(benchmark.ROOT / name) for name in ("src", ".")]
    return subprocess.run(
        [*binding, interpreter, "-B", program, "--json", str(report), *options],
        cwd=benchmark.ROOT,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(folders)},
        capture_output=True,
        text=True,
        timeout=time_limit(600),
        check=False,
    )


def test_the_program_measures_five_lanes_or_names_the_absent_ones(tmp_path: Path) -> None:
    """With all lanes the events are those of the public model. Otherwise the refusal names what is not here."""
    report = tmp_path / "sra.json"
    run = _start(report)
    absent = [lane for lane in benchmark.BACKENDS if not backend_available(lane)]
    if absent:
        assert (run.returncode, run.stderr) == (2, "")
        assert run.stdout == f"Missing required backend(s): {', '.join(absent)}\n"
        assert not report.exists()
        return
    assert (run.returncode, run.stdout, run.stderr) == (0, "", "")
    record = json.loads(report.read_text(encoding="utf-8"))
    drive = np.tile(np.array([0.0, 10.0, 25.0, 50.0]), 5_000)
    uniforms = np.random.default_rng(42).random(20_000)
    model = simulate_sc_stochastic_rate_adaptation(drive, uniforms, backend="python")
    events = np.asarray(model["events"], dtype=np.int64)
    assert record["event_trace_sha256"] == hashlib.sha256(events.tobytes()).hexdigest()
    assert set(record["backend_summary"]) == set(benchmark.BACKENDS)
    for lane, row in record["backend_summary"].items():
        assert row["events"] == events.sum() > 0
        assert row["median_ns"] > 0
        assert 0.0 <= row["max_adaptation_error"] <= PARITY_ATOL[lane]
    for key, path in {**benchmark.SOURCE_FILES, **benchmark.BINARY_FILES}.items():
        content = (benchmark.ROOT / path).read_bytes()
        assert record["source_hashes"][key] == hashlib.sha256(content).hexdigest()


def test_an_unbound_program_and_one_without_its_lanes_refuse(tmp_path: Path) -> None:
    """Nothing is written for a measurement that is not controlled or not complete."""
    report = tmp_path / "invalid.json"
    processors = sorted(os.sched_getaffinity(0))
    if len(processors) > 1:
        unbound = _start(report, pinned=False)
        assert (unbound.returncode, unbound.stderr) == (2, "")
        assert unbound.stdout == f"Refusing unpinned benchmark; affinity is {processors}\n"
    withheld = ["sc-neurocore-engine", "juliacall"]
    interpreter = reduced_interpreter(tmp_path / "environment", withheld=withheld)
    incomplete = _start(report, interpreter=str(interpreter))
    assert (incomplete.returncode, incomplete.stderr) == (2, "")
    assert incomplete.stdout.startswith("Missing required backend(s): rust, julia")
    assert not report.exists()
