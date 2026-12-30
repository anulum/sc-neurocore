# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Checks of the benchmark programs of the batch models

"""Hold a report of a batch benchmark against the public model and against the host of its run.

Each program gives one neuron model a fixed state and a fixed drive and measures the whole batch in every language. A
test describes the same workload with the public model, computes it in Python and compares the report with the result.
"""

from __future__ import annotations

import hashlib
import importlib.util
import platform
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from tests.benchmark_program import LIBRARY_LANES, BenchmarkHost, ProgramRun
from tests.benchmark_program_rate_reports import expect_rate_order
from tests.benchmark_program_reports import (
    committed_record,
    expect_gated_sources,
    expect_source_digests,
    file_digest,
    tool_version,
)
from tests.studio_linked_installation import REPOSITORY
from tools.benchmark_evidence_gate import committed_source_hash_failures

#: The workload of the tests. The models need no more steps to leave their first state.
STEPS = 2_000
REPEATS = 2
SHORT = ("--steps", str(STEPS), "--repeats", str(REPEATS))


@dataclass(frozen=True)
class Batch:
    """The workload of one program, described with the public model.

    Attributes
    ----------
    kernel : str
        Name of the neuron model.
    sources : tuple[str, ...]
        The files that the program declares as its sources.
    traces : tuple[str, ...]
        The traces in the order of their columns in the digest.
    simulate : Callable[[int], tuple[Mapping[str, Any], Mapping[str, float]]]
        Computes the traces and the last state for a number of steps in Python.
    tolerances : Mapping[str, float]
        How far each lane may lie from Python.
    """

    kernel: str
    sources: tuple[str, ...]
    traces: tuple[str, ...]
    simulate: Callable[[int], tuple[Mapping[str, Any], Mapping[str, float]]]
    tolerances: Mapping[str, float]


def _digest(columns: list[npt.NDArray[np.float64]]) -> str:
    """Return the digest of the traces, step by step in little-endian numbers."""
    return hashlib.sha256(np.column_stack(columns).astype("<f8").tobytes()).hexdigest()


def _expect_parity(row: Mapping[str, Any], tolerance: float) -> None:
    """Check what a row says about its distance from Python."""
    assert row["trace_matches_python"] is True
    assert row["final_state_matches_python"] is True
    assert row.get("spike_count_matches_python", True) is True
    assert row["trace_mismatch_count"] == 0
    assert row["parity_atol"] == tolerance
    assert 0.0 <= row["parity_max_abs_diff"] <= tolerance
    assert 0.0 <= row["final_state_max_abs_diff"] <= tolerance


def expect_batch(run: ProgramRun, batch: Batch) -> list[str]:
    """Check that every measured lane computed the workload of the public model.

    Parameters
    ----------
    run : ProgramRun
        A run with the options ``SHORT``.
    batch : Batch
        The workload.

    Returns
    -------
    list[str]
        The measured lanes.
    """
    assert (run.returncode, run.errors) == (0, "")
    report = run.written()
    traces, final = batch.simulate(STEPS)
    measured = expect_rate_order(report, repeats=REPEATS)
    lanes = report["backends"]
    assert lanes["python"]["trace_sha256"] == _digest([traces[name] for name in batch.traces])
    for lane in measured:
        row, tolerance = lanes[lane], batch.tolerances[lane]
        _expect_parity(row, tolerance)
        assert row["final_state"] == {
            name: pytest.approx(value, abs=tolerance, rel=0.0) for name, value in final.items()
        }
        if "spikes" in traces:
            assert row["spike_count"] == np.count_nonzero(traces["spikes"]) > 0
    workload = report["workload"]
    assert (workload["n_steps"], workload["repeats"], workload["warmup_steps"]) == (2_000, 2, 1_000)
    assert report["verification"]["rust_safety"]["passed"] is True
    return measured


def expect_binaries(host: BenchmarkHost, report: Mapping[str, Any], measured: list[str]) -> None:
    """Check that a report binds the engine and the libraries of the measured lanes and no other file.

    Parameters
    ----------
    host : BenchmarkHost
        The host of the program.
    report : Mapping[str, Any]
        The report of a run on this host.
    measured : list[str]
        The measured lanes.
    """
    files = {
        f"{lane}_shared_library": host.library(lane) for lane in LIBRARY_LANES if lane in measured
    }
    shown = {name: str(file.relative_to(host.repository)) for name, file in files.items()}
    if "rust" in measured:
        engine = importlib.util.find_spec("sc_neurocore_engine.sc_neurocore_engine")
        assert engine is not None and engine.origin is not None
        files["rust_extension"] = Path(engine.origin)
        shown["rust_extension"] = f"$WHEEL_SITE/sc_neurocore_engine/{Path(engine.origin).name}"
    recorded = report["binary_hashes"]
    assert set(recorded) == set(files)
    for name, file in files.items():
        assert recorded[name]["sha256"] == file_digest(file)
        assert recorded[name]["size_bytes"] == file.stat().st_size
        if not file.is_symlink():
            assert recorded[name]["path"] == shown[name]


def expect_batch_host(
    host: BenchmarkHost, run: ProgramRun, batch: Batch, measured: list[str]
) -> None:
    """Check that a report describes the sources, the binaries, the runtimes and the host of its run.

    Parameters
    ----------
    host : BenchmarkHost
        The host of the program.
    run : ProgramRun
        A run that wrote a report.
    batch : Batch
        The workload.
    measured : list[str]
        The measured lanes.
    """
    expect_source_digests(host, run, batch.sources)
    expect_runtimes(host, run, measured)


def expect_runtimes(host: BenchmarkHost, run: ProgramRun, measured: list[str]) -> None:
    """Check that a report describes the binaries, the runtimes and the host of its run.

    Parameters
    ----------
    host : BenchmarkHost
        The host of the program.
    run : ProgramRun
        A run with a report.
    measured : list[str]
        The measured lanes.
    """
    report = run.written()
    expect_binaries(host, report, measured)
    environment = dict(report["environment"])
    assert len(environment.pop("load_average")) == 3
    julia, go = environment.pop("julia_runtime"), environment.pop("go_binary")
    assert environment == {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "processor": platform.processor() or "unknown",
        "affinity": run.processors,
        "rustc": tool_version(host, "rust"),
        "julia_cli": tool_version(host, "julia"),
        "go_cli": tool_version(host, "go"),
        "mojo_cli": tool_version(host, "mojo"),
        "mojo_pixi": "unavailable",
    }
    assert re.fullmatch(r"\d+\.\d+\.\d+" if "julia" in measured else "unavailable", julia)
    if "go" in measured:
        assert re.fullmatch(r"go\d+\.\d+(?:\.\d+)?", go["go_version"])
        assert go["cgo_enabled"] == go["build_settings"]["CGO_ENABLED"] == "1"
    else:
        assert go == "unavailable"
    assert report["meta"]["single_cpu_pinned"] is (len(run.processors) == 1)


def expect_stored_batch(batch: Batch) -> None:
    """Check the stored record of a program: all lanes, the result of the model and the sources of its commit.

    Parameters
    ----------
    batch : Batch
        The workload.
    """
    name = f"bench_{batch.kernel}.json"
    path = REPOSITORY / "benchmarks/results" / name
    assert str(REPOSITORY) not in path.read_text(encoding="utf-8")
    record = committed_record(name)
    workload = record["workload"]
    order = expect_rate_order(record, repeats=workload["repeats"])
    assert order == ["python", "rust", "julia", "go", "mojo"]
    _, final = batch.simulate(workload["n_steps"])
    for lane in order:
        _expect_parity(record["backends"][lane], batch.tolerances[lane])
        assert record["backends"][lane]["final_state"] == {
            key: pytest.approx(value, abs=1.0e-6, rel=0.0) for key, value in final.items()
        }
    assert record["verification"]["rust_safety"]["passed"] is True
    assert record["meta"]["single_cpu_pinned"] is True
    assert set(record["binary_hashes"]) == {
        "rust_extension",
        "go_shared_library",
        "mojo_shared_library",
    }
    assert not committed_source_hash_failures(path, repo_root=REPOSITORY)
    expect_gated_sources(name, batch.sources)


__all__ = [
    "REPEATS",
    "SHORT",
    "STEPS",
    "Batch",
    "expect_batch",
    "expect_batch_host",
    "expect_binaries",
    "expect_runtimes",
    "expect_stored_batch",
]
