# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — the benchmark program of the Lapicque excitation model, started as a user starts it
"""What ``benchmarks/bench_model_lapicque.py`` measures and records, and the record in the repository."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

import numpy as np
import pytest

from benchmarks import bench_model_lapicque as program
from tests.benchmark_program import BenchmarkHost, ProgramRun, benchmark_host
from tests.benchmark_program_reports import (
    committed_record,
    expect_measured_lanes,
    expect_source_digests,
    expect_this_host,
)
from tests.studio_linked_installation import REPOSITORY
from tools.benchmark_evidence_gate import committed_source_hash_failures

RECORD = "bench_lapicque.json"
STEPS = 100_000
ATOL = 5.0e-15

#: The polarisation 2 (1 - exp(-t)) of the workload reaches the threshold 1 at t = ln 2, and a step lasts 0.01.
EXCITED_STEP = math.ceil(math.log(2.0) / 0.01) - 1


def _expect_the_excitation(row: dict[str, Any]) -> None:
    """Check a lane against the closed solution: one excitation and then the resting polarisation 2."""
    events = np.zeros(STEPS, dtype=np.uint8)
    events[EXCITED_STEP] = 1
    assert row["event_count"] == 1
    assert row["uint8_event_sha256"] == hashlib.sha256(events.tobytes()).hexdigest()
    assert row["event_vector_matches_python"] is True
    assert 0.0 <= row["parity_max_abs_diff"] <= ATOL
    assert row["final_state"] == {"v": pytest.approx(2.0, abs=1.0e-13), "excited": True}


def _expect_the_description(report: dict[str, Any]) -> None:
    """Check the name of the measurement and its workload."""
    assert report["schema_version"] == "sc-neurocore.polyglot-benchmark.v1"
    assert report["kernel"] == "lapicque_1907_exact_polarization_complete_packet"
    assert report["workload"] == {
        "n_steps": STEPS,
        "repeats": 7,
        "source_voltage": 22.0,
        "parameters": (
            "Lapicque 1907 normalized profile; K=1.1, R=10, rho=1, beta=1 ms; "
            "exact constant-source-voltage flow; first-attainment latch; no automatic reset"
        ),
        "trace_atol": ATOL,
    }


@pytest.fixture(scope="module")
def host(tmp_path_factory: pytest.TempPathFactory) -> BenchmarkHost:
    """Lay out a host with every lane that the checkout or its compilers can give."""
    return benchmark_host(tmp_path_factory.mktemp("lapicque"), "lapicque")


@pytest.fixture(scope="module")
def measured(host: BenchmarkHost) -> ProgramRun:
    """Measure every lane that this host has, once."""
    return host.measure_what_is_here()


@pytest.fixture(scope="module")
def plain(tmp_path_factory: pytest.TempPathFactory) -> BenchmarkHost:
    """Lay out a host with Python only, for which a test builds a library."""
    root = tmp_path_factory.mktemp("lapicque_plain")
    return benchmark_host(root, "lapicque", without=("rust", "julia", "go", "mojo"))


def test_every_lane_of_the_host_is_excited_once_at_the_time_of_the_closed_solution(
    measured: ProgramRun,
) -> None:
    """Each lane has its one event in the step in which the polarisation reaches the threshold."""
    assert (measured.returncode, measured.errors) == (0, "")
    report = measured.written()
    order = expect_measured_lanes(measured)
    assert {"python", "rust"} <= set(order)
    for lane in order:
        _expect_the_excitation(report["backends"][lane])
    _expect_the_description(report)


def test_the_program_prints_what_it_wrote(measured: ProgramRun) -> None:
    """The text names the lanes in the measured order, each with its difference and its events."""
    report = measured.written()
    order = report["measured_order"]
    lines = measured.output.splitlines()
    assert lines[0] == "Lapicque benchmark: 100000 steps x 7 repeats"
    for line, lane in zip(lines[1:], order, strict=False):
        difference = report["backends"][lane]["parity_max_abs_diff"]
        assert line.split(":")[0].strip() == lane
        assert line.endswith(f"max|delta|={difference:.3e}  events=1")
    assert f"Measured order: {', '.join(order)}" in lines


def test_the_report_binds_its_sources_and_its_host(
    host: BenchmarkHost, measured: ProgramRun
) -> None:
    """The digests are those of the measured files, and the host is the one that the test finds."""
    expect_source_digests(host, measured, program.SOURCE_PATHS)
    expect_this_host(host, measured)


@pytest.mark.parametrize(
    ("change", "code", "count"),
    [
        ("events[0] = 1", 3, 2),
        ("events = append(events[1:], events[0])", 3, 1),
        ("trace[0] += 1.0e-9", 4, 1),
    ],
    ids=["one event more", "the event one step earlier", "another polarisation"],
)
def test_a_library_that_differs_ends_the_program_with_the_code_of_the_difference(
    plain: BenchmarkHost, change: str, code: int, count: int
) -> None:
    """The steps of the events and the polarisation are compared each on their own."""
    written = "voltageDestination := unsafe.Slice((*float64)(unsafe.Pointer(outputVoltage)), n+1)"
    with plain.other_source("go", written, f"{change}\n\t{written}"):
        plain.build_library("go")
    run = plain.run("--allow-unavailable-backends")
    assert run.returncode == code
    row = run.written()["backends"]["go"]
    assert row["event_count"] == count
    assert row["event_vector_matches_python"] is (code == 4)
    difference = pytest.approx(1.0e-9, rel=1.0e-6) if code == 4 else pytest.approx(0.0, abs=ATOL)
    assert row["parity_max_abs_diff"] == difference


def test_the_record_in_the_repository_holds_the_excitation_and_its_sources() -> None:
    """The stored measurement has all five lanes and the sources of its commit, and a gate compares each of them."""
    path = REPOSITORY / "benchmarks/results" / RECORD
    assert str(REPOSITORY) not in path.read_text(encoding="utf-8")
    record = committed_record(RECORD)
    _expect_the_description(record)
    assert sorted(record["measured_order"]) == ["go", "julia", "mojo", "python", "rust"]
    for row in record["backends"].values():
        assert (row["available"], row["used"]) == (True, True)
        _expect_the_excitation(row)
    assert record["meta"]["single_cpu_pinned"] is True
    assert not committed_source_hash_failures(path, repo_root=REPOSITORY)
    manifest = REPOSITORY / "benchmarks/benchmark_regression_gates.json"
    gates = json.loads(manifest.read_text(encoding="utf-8"))["gates"]
    compared = {gate["id"]: gate.get("source_hashes") for gate in gates}
    assert compared["lapicque-exact-flow-multibackend-local-regression"] == {
        source: f"source_hashes.{source}" for source in program.SOURCE_PATHS
    }
