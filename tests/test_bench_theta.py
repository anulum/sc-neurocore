# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — the benchmark program of the theta neuron, started as a user starts it
"""What ``benchmarks/bench_model_theta.py`` measures, records and refuses, and the record in the repository."""

from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from benchmarks import bench_model_theta as program
from tests.benchmark_program import BenchmarkHost, ProgramRun, benchmark_host
from tests.benchmark_program_reports import (
    committed_record,
    expect_measured_lanes,
    expect_source_digests,
    expect_this_host,
)
from tests.studio_linked_installation import REPOSITORY
from tools.benchmark_evidence_gate import committed_source_hash_failures

RECORD = "local_python_2026-06-16_theta_exact_flow.json"
STEPS = 100_000
#: At a constant drive I the angle is 2 atan(r tan(r t)) with r = sqrt(I), here for I = 1/2 and steps of 0.01.
TURN = math.sqrt(0.5) * 0.01 * np.arange(STEPS + 1)
ATOL = 2.0e-12


def _angles() -> npt.NDArray[np.float64]:
    """Return the angle after every step from the solution in closed form."""
    angles: npt.NDArray[np.float64] = 2.0 * np.arctan(math.sqrt(0.5) * np.tan(TURN[1:]))
    return angles


def _events() -> npt.NDArray[np.uint8]:
    """Return the steps in which the solution passes the angle pi: r t passes an odd multiple of pi / 2."""
    passed = np.floor(TURN / math.pi + 0.5)
    return np.diff(passed).astype(np.uint8)


def _expect_the_flow(row: dict[str, Any]) -> None:
    """Check a lane against the solution in closed form."""
    events = _events()
    assert row["event_count"] == np.count_nonzero(events)
    assert row["event_count_matches_python"] is True
    assert row["event_vector_matches_python"] is True
    assert row["uint8_event_sha256"] == hashlib.sha256(events.tobytes()).hexdigest()
    assert 0.0 <= row["parity_max_circular_phase_diff"] <= ATOL
    # 100 000 steps add their rounding errors; the closed form has only one.
    assert row["final_state"] == {"theta": pytest.approx(_angles()[-1], abs=1.0e-9)}


def _expect_the_description(report: dict[str, Any]) -> None:
    """Check the workload and the order in which the model asks for its lanes."""
    assert report["workload"] == {
        "n_steps": STEPS,
        "repeats": 7,
        "current": 0.5,
        "parameters": "Theta factory defaults; tangent-half-angle exact constant-current flow",
        "circular_phase_atol": ATOL,
    }
    assert report["schema_version"] == "sc-neurocore.polyglot-benchmark.v1"
    assert report["kernel"] == "theta_tangent_half_angle_exact_constant_current_flow"
    assert report["dispatcher_order"] == ["go", "julia", "mojo", "rust", "python"]


@pytest.fixture(scope="module")
def host(tmp_path_factory: pytest.TempPathFactory) -> BenchmarkHost:
    """Lay out a host with every lane that the checkout or its compilers can give."""
    return benchmark_host(tmp_path_factory.mktemp("theta"), "theta")


@pytest.fixture(scope="module")
def measured(host: BenchmarkHost) -> ProgramRun:
    """Measure every lane that this host has, once."""
    return host.measure_what_is_here()


@pytest.fixture(scope="module")
def plain(tmp_path_factory: pytest.TempPathFactory) -> BenchmarkHost:
    """Lay out a host with Python only, for which a test builds a changed library."""
    root = tmp_path_factory.mktemp("theta_plain")
    return benchmark_host(root, "theta", without=("rust", "julia", "go", "mojo"))


def test_every_lane_of_the_host_follows_the_exact_flow(measured: ProgramRun) -> None:
    """Each lane fires in the steps of the closed form and ends at its angle."""
    assert (measured.returncode, measured.errors) == (0, "")
    report = measured.written()
    order = expect_measured_lanes(measured)
    assert {"python", "rust"} <= set(order)
    for lane in order:
        _expect_the_flow(report["backends"][lane])
    _expect_the_description(report)


def test_the_program_prints_what_it_wrote(measured: ProgramRun) -> None:
    """The text names the lanes in the measured order, each with its difference and its events."""
    report = measured.written()
    order = report["measured_order"]
    lines = measured.output.splitlines()
    assert lines[0] == "Theta benchmark: 100000 steps x 7 repeats"
    for line, lane in zip(lines[1:], order, strict=False):
        difference = report["backends"][lane]["parity_max_circular_phase_diff"]
        assert line.split(":")[0].strip() == lane
        assert line.endswith(f"max circular delta={difference:.3e}  events={_events().sum()}")
    assert f"Measured order: {', '.join(order)}" in lines
    assert "Rust safety tests: PASS" in lines


def test_the_report_binds_its_sources_and_its_host(
    host: BenchmarkHost, measured: ProgramRun
) -> None:
    """The digests are those of the measured files, and the host is the one that the test finds."""
    expect_source_digests(host, measured, program.SOURCE_PATHS)
    expect_this_host(host, measured)


def test_the_safety_module_is_compiled_and_run(measured: ProgramRun) -> None:
    """The report keeps the end of the real test run of the crate."""
    safety = measured.written()["verification"]["rust_safety"]
    assert (safety["passed"], safety["returncode"]) == (True, 0)
    assert safety["command"].endswith("accel/rust/Cargo.toml theta::tests")
    assert any(
        line.startswith("test result: ok. 11 passed; 0 failed;") for line in safety["output_tail"]
    )


@pytest.mark.parametrize(
    ("change", "difference"),
    [("eventTrace[0] = 1", 1), ("eventTrace = append(eventTrace[n-1:], eventTrace[:n-1]...)", 0)],
    ids=["one event more", "events one step later"],
)
def test_a_library_with_other_events_ends_the_program_with_the_parity_code(
    plain: BenchmarkHost, change: str, difference: int
) -> None:
    """The number of events and their steps are compared each on their own."""
    written = "copy(unsafe.Slice((*uint8)(unsafe.Pointer(events)), n), eventTrace)"
    with plain.other_source("go", written, f"{change}\n\t\t{written}"):
        plain.build_library("go")
    run = plain.run("--allow-unavailable-backends")
    assert run.returncode == 3
    row = run.written()["backends"]["go"]
    assert row["event_count"] == np.count_nonzero(_events()) + difference
    assert row["event_count_matches_python"] is (difference == 0)
    assert row["event_vector_matches_python"] is False
    assert row["parity_max_circular_phase_diff"] <= ATOL


def test_a_library_with_another_angle_ends_the_program_with_the_state_code(
    plain: BenchmarkHost,
) -> None:
    """An angle on the other side of pi differs by the short way round the circle, and that is still too much.

    The library mirrors the angle nearest to pi. It leaves the last one, which the model compares with the final state.
    """
    written = "copy(stagedPhase, trace)"
    mirrored = """copy(stagedPhase, trace)
	farthest := 0
	for index, angle := range trace[:n-1] {
		if math.Abs(angle) > math.Abs(trace[farthest]) {
			farthest = index
		}
	}
	stagedPhase[farthest] = -trace[farthest]"""
    with plain.other_source("go", written, mirrored):
        plain.build_library("go")
    run = plain.run("--allow-unavailable-backends")
    assert run.returncode == 4
    row = run.written()["backends"]["go"]
    assert row["event_vector_matches_python"] is True
    way = 2.0 * (math.pi - float(np.max(np.abs(_angles()))))
    assert row["parity_max_circular_phase_diff"] == pytest.approx(way, abs=1.0e-9)
    assert way < 0.02


def test_the_record_in_the_repository_holds_the_flow_and_its_sources() -> None:
    """The stored measurement has all five lanes, the same events and the sources of its commit."""
    record = committed_record(RECORD)
    _expect_the_description(record)
    assert sorted(record["measured_order"]) == ["go", "julia", "mojo", "python", "rust"]
    for row in record["backends"].values():
        assert (row["available"], row["used"]) == (True, True)
        _expect_the_flow(row)
    assert record["verification"]["rust_safety"]["passed"] is True
    path = REPOSITORY / "benchmarks/results" / RECORD
    assert not committed_source_hash_failures(path, repo_root=REPOSITORY)
