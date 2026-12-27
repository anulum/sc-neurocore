# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — the benchmark program of the perfect integrator, started as a user starts it
"""What ``benchmarks/bench_model_perfect_integrator.py`` measures and records, and the record in the repository."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import pytest

from benchmarks import bench_model_perfect_integrator as program
from tests.benchmark_program import BenchmarkHost, ProgramRun, benchmark_host
from tests.benchmark_program_reports import (
    committed_record,
    expect_measured_lanes,
    expect_source_digests,
    expect_this_host,
)
from tests.studio_linked_installation import REPOSITORY
from tools.benchmark_evidence_gate import committed_source_hash_failures

RECORD = "bench_perfect_integrator.json"
STEPS = 100_000


def _expect_the_staircase(row: dict[str, Any]) -> None:
    """Check a lane against the integral: 0.5, then exactly the threshold 1, which is not above it, then a reset."""
    voltage = np.resize(np.array([0.5, 1.0, 0.0], dtype="<f8"), STEPS)
    events = np.resize(np.array([0, 0, 1], dtype=np.uint8), STEPS)
    assert row["event_count"] == STEPS // 3
    assert row["event_vector_matches_python"] is True
    assert row["event_sha256"] == hashlib.sha256(events.tobytes()).hexdigest()
    assert row["voltage_sha256"] == hashlib.sha256(voltage.tobytes()).hexdigest()
    assert row["parity_max_abs_diff"] == 0.0
    assert row["final_state"] == {"v": 0.5}


def _expect_the_description(report: dict[str, Any]) -> None:
    """Check the name of the measurement and its workload."""
    assert report["schema_version"] == "sc-neurocore.polyglot-benchmark.v1"
    assert report["kernel"] == "perfect_integrator_naud_gerstner_2012_exact_complete_packet"
    assert report["workload"] == {
        "n_steps": STEPS,
        "repeats": 7,
        "current": 5.0,
        "parameters": (
            "Naud-Gerstner 2012 source profile; exact held-current integral; strict > reset"
        ),
        "trace_atol": 0.0,
    }


@pytest.fixture(scope="module")
def host(tmp_path_factory: pytest.TempPathFactory) -> BenchmarkHost:
    """Lay out a host with every lane that the checkout or its compilers can give."""
    return benchmark_host(tmp_path_factory.mktemp("perfect_integrator"), "perfect_integrator")


@pytest.fixture(scope="module")
def measured(host: BenchmarkHost) -> ProgramRun:
    """Measure every lane that this host has, once."""
    return host.measure_what_is_here()


@pytest.fixture(scope="module")
def plain(tmp_path_factory: pytest.TempPathFactory) -> BenchmarkHost:
    """Lay out a host with Python only, for which a test builds a library."""
    root = tmp_path_factory.mktemp("perfect_integrator_plain")
    return benchmark_host(root, "perfect_integrator", without=("rust", "julia", "go", "mojo"))


def test_every_lane_of_the_host_gives_every_bit_of_the_integral(measured: ProgramRun) -> None:
    """Each lane has the voltages and the events of the exact integral."""
    assert (measured.returncode, measured.errors) == (0, "")
    report = measured.written()
    order = expect_measured_lanes(measured)
    assert {"python", "rust"} <= set(order)
    for lane in order:
        _expect_the_staircase(report["backends"][lane])
    _expect_the_description(report)


def test_the_program_prints_what_it_wrote(measured: ProgramRun) -> None:
    """The text names the lanes in the measured order, each with its difference and its events."""
    order = measured.written()["measured_order"]
    lines = measured.output.splitlines()
    assert lines[0] == "Perfect Integrator benchmark: 100000 steps x 7 repeats"
    for line, lane in zip(lines[1:], order, strict=False):
        assert line.split(":")[0].strip() == lane
        assert line.endswith("max|delta|=0.000e+00  events=33333")
    assert f"Measured order: {', '.join(order)}" in lines


def test_the_report_binds_its_sources_and_its_host(
    host: BenchmarkHost, measured: ProgramRun
) -> None:
    """The digests are those of the measured files, and the host is the one that the test finds."""
    expect_source_digests(host, measured, program.SOURCE_PATHS)
    expect_this_host(host, measured)


@pytest.mark.parametrize(
    ("change", "code", "count", "difference"),
    [
        ("events[0] = 1", 3, 33_334, 0.0),
        ("events = append(events[1:], events[0])", 3, 33_333, 0.0),
        ("trace[0] = 0.5000000000000001", 4, 33_333, 2.0**-53),
    ],
    ids=["one event more", "events one step earlier", "another last bit"],
)
def test_a_library_that_differs_ends_the_program_with_the_code_of_the_difference(
    plain: BenchmarkHost, change: str, code: int, count: int, difference: float
) -> None:
    """The steps of the events are compared, and a voltage may not differ in a single bit."""
    written = "voltage := make([]float64, n+1)"
    with plain.other_source("go", written, f"{change}\n\t{written}"):
        plain.build_library("go")
    run = plain.run("--allow-unavailable-backends")
    assert run.returncode == code
    row = run.written()["backends"]["go"]
    assert row["event_count"] == count
    assert row["event_vector_matches_python"] is (code == 4)
    assert row["parity_max_abs_diff"] == difference


def test_the_record_in_the_repository_holds_the_integral_and_its_sources() -> None:
    """The stored measurement has all five lanes and the sources of its commit."""
    path = REPOSITORY / "benchmarks/results" / RECORD
    assert str(REPOSITORY) not in path.read_text(encoding="utf-8")
    record = committed_record(RECORD)
    _expect_the_description(record)
    assert sorted(record["measured_order"]) == ["go", "julia", "mojo", "python", "rust"]
    for row in record["backends"].values():
        assert (row["available"], row["used"]) == (True, True)
        _expect_the_staircase(row)
    assert record["meta"]["single_cpu_pinned"] is True
    assert set(program.SOURCE_PATHS) <= set(record["source_hashes"])
    assert not committed_source_hash_failures(path, repo_root=REPOSITORY)
