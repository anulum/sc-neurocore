# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the benchmark program of the integer quadratic neuron

"""Start the benchmark of the IQIF neuron as its user does and compare every lane with the rule of Wu et al."""

from __future__ import annotations

import hashlib
from functools import cache
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from benchmarks import bench_model_iqif as program
from tests.benchmark_program import BenchmarkHost, ProgramRun, benchmark_host
from tests.benchmark_program_batches import expect_binaries
from tests.benchmark_program_reports import (
    committed_record,
    expect_gated_sources,
    expect_measured_lanes,
    expect_only_local_claims,
    expect_source_digests,
    expect_this_host,
)
from tests.studio_linked_installation import REPOSITORY
from tools.benchmark_evidence_gate import committed_source_hash_failures

RECORD = "local_python_2026-07-14_iqif.json"
STEPS = 200_000


@cache
def _solution() -> tuple[npt.NDArray[np.int64], int]:
    """Return the states and the number of events, with the integer rule and the tutorial's values written out here."""
    trace = np.empty(STEPS, dtype=np.int64)
    v, events = 128, 0
    for step in range(STEPS):
        force = 128 - v if v < (128 + 200) // 2 else v - 200
        v += (force >> 3) + 10
        if v > 255:
            v = 128
            events += 1
        v = max(v, 0)
        trace[step] = v
    return trace, events


def _expect_the_solution(report: dict[str, Any], lanes: list[str]) -> None:
    """Check the description, and every lane number by number against the rule."""
    assert report["kernel"] == "iqif_integer_q03_batch"
    workload = report["workload"]
    assert (workload["n_steps"], workload["repeats"], workload["current"]) == (STEPS, 7, 10)
    expect_only_local_claims(report)
    trace, events = _solution()
    for lane in lanes:
        row = report["backends"][lane]
        assert row["trace_sha256"] == hashlib.sha256(trace.astype("<i8").tobytes()).hexdigest()
        assert (row["event_count"], row["final_state"]) == (events, {"v": int(trace[-1])})
        assert row["trace_matches_python"] is row["event_count_matches_python"] is True
        assert row["final_state_matches_python"] is True
        assert (row["trace_mismatch_count"], row["parity_max_abs_diff"]) == (0, 0)
        assert len(row["samples_call_ms"]) == 7
        assert row["maximum_call_ms"] == max(row["samples_call_ms"])
    native = [lane for lane in report["measured_order"] if lane != "python"]
    assert report["auto_backend_order"] == [*native, "python"]
    assert report["recommended_auto_backend"] == native[0]
    assert report["fastest_measured_native_backend"] == native[0]
    assert report["verification"]["rust_safety"]["passed"] is True


@pytest.fixture(scope="module")
def host(tmp_path_factory: pytest.TempPathFactory) -> BenchmarkHost:
    """Lay out a host with every lane that the checkout or its compilers can give."""
    return benchmark_host(tmp_path_factory.mktemp("iqif"), "iqif")


@pytest.fixture(scope="module")
def measured(host: BenchmarkHost) -> ProgramRun:
    """Measure every lane that this host has, once."""
    return host.measure_what_is_here()


@pytest.fixture(scope="module")
def plain(tmp_path_factory: pytest.TempPathFactory) -> BenchmarkHost:
    """Lay out a host with Python only, for which a test builds a library."""
    root = tmp_path_factory.mktemp("iqif_plain")
    return benchmark_host(root, "iqif", without=("rust", "julia", "go", "mojo"))


def test_every_lane_of_the_host_follows_the_rule(measured: ProgramRun) -> None:
    """Each lane has the states of the rule, number by number."""
    assert (measured.returncode, measured.errors) == (0, "")
    order = expect_measured_lanes(measured)
    assert {"python", "rust"} <= set(order)
    _expect_the_solution(measured.written(), order)


def test_the_program_prints_what_it_wrote(measured: ProgramRun) -> None:
    """The text names the lanes in the measured order, each with its events and its last state."""
    order = measured.written()["measured_order"]
    lines = measured.output.splitlines()
    trace, events = _solution()
    assert lines[0] == "IQIF benchmark: 200000 steps x 7 repeats"
    for line, lane in zip(lines[1:], order, strict=False):
        assert line.split(":")[0].strip() == lane
        assert line.endswith(f"mismatches=0  events={events}  v={trace[-1]}")
    assert f"Measured order: {', '.join(order)}" in lines
    assert "Rust safety tests: PASS" in lines


def test_the_report_binds_its_sources_its_binaries_and_its_host(
    host: BenchmarkHost, measured: ProgramRun
) -> None:
    """The digests are those of the files that were used, and the host is the one that the test finds."""
    report = measured.written()
    expect_source_digests(host, measured, program.SOURCE_PATHS)
    expect_binaries(host, report, report["measured_order"])
    expect_this_host(host, measured)


@pytest.mark.parametrize(
    ("change", "different"),
    [
        ("staged[0]++", {"trace"}),
        ("staged[n-1], final.V = staged[n-1]+1, final.V+1", {"trace", "final_state"}),
        ("spikes++", {"event_count"}),
    ],
    ids=["another state", "another last state", "one event more"],
)
def test_a_library_that_differs_ends_the_program_with_the_code_of_the_difference(
    plain: BenchmarkHost, change: str, different: set[str]
) -> None:
    """The states, the last state and the number of the events are compared each on their own."""
    written = "staged[n] = float64(final.V)"
    with plain.other_source("go", written, f"{change}\n\t{written}"):
        plain.build_library("go")
    run = plain.run("--allow-unavailable-backends")
    assert run.returncode == 3, run.errors
    row = run.written()["backends"]["go"]
    for part in ("trace", "final_state", "event_count"):
        assert row[f"{part}_matches_python"] is (part not in different)


def test_the_record_in_the_repository_follows_the_rule_and_holds_its_sources() -> None:
    """The stored measurement has all five lanes, the states of the rule and the sources of its commit."""
    path = REPOSITORY / "benchmarks/results" / RECORD
    assert str(REPOSITORY) not in path.read_text(encoding="utf-8")
    record = committed_record(RECORD)
    assert sorted(record["measured_order"]) == ["go", "julia", "mojo", "python", "rust"]
    _expect_the_solution(record, record["measured_order"])
    assert record["meta"]["single_cpu_pinned"] is True
    assert set(record["binary_hashes"]) == {
        "rust_extension",
        "go_shared_library",
        "mojo_shared_library",
    }
    assert not committed_source_hash_failures(path, repo_root=REPOSITORY)
    expect_gated_sources(RECORD, program.SOURCE_PATHS)
