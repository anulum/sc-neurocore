# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — the benchmark program of the escape-rate neuron, started as a user starts it
"""What ``benchmarks/bench_model_escape_rate.py`` measures and records, and the record in the repository."""

from __future__ import annotations

import math
from functools import cache
from typing import Any

import pytest

from benchmarks import bench_model_escape_rate as program
from tests.benchmark_program import BenchmarkHost, ProgramRun, benchmark_host
from tests.benchmark_program_draws import PERIOD, lfsr16_registers
from tests.benchmark_program_reports import (
    committed_record,
    expect_measured_lanes,
    expect_only_local_claims,
    expect_source_digests,
    expect_this_host,
)
from tests.studio_linked_installation import REPOSITORY
from tools.benchmark_evidence_gate import committed_source_hash_failures

RECORD = "local_python_2026-07-14_escape_rate_lfsr16.json"
STEPS = 200_000
SEED = 0x1234
ATOL = 2.0e-14


@cache
def _solution() -> tuple[int, dict[str, float]]:
    """Return the events and the last state of the workload, from the closed flow since the last reset.

    The voltage rises to -68 + 1.3 * 17 with the time constant 12.5. A step of 0.25 has an event with the probability
    1 - exp(-rate * 0.25), whose rate is 0.02 at the threshold -52 and changes by the factor e with every 4 units.
    """
    resting = -68.0 + 1.3 * 17.0
    start, since, events = -64.0, 0, 0
    voltage = start
    registers = lfsr16_registers(SEED, STEPS).tolist()
    for register in registers:
        since += 1
        voltage = resting + (start - resting) * math.exp(-0.02 * since)
        chance = 1.0 - math.exp(-0.25 * 0.02 * math.exp((voltage + 52.0) / 4.0))
        if register <= chance * PERIOD:
            start, since, voltage = -66.0, 0, -66.0
            events += 1
    return events, {"v": voltage, "rng_state": registers[-1]}


def _expect_the_solution(row: dict[str, Any]) -> None:
    """Check a lane against the closed flow and the independent random stream."""
    events, state = _solution()
    assert row["event_count"] == events
    assert row["event_count_matches_python"] is True
    assert row["rng_state_matches_python"] is True
    assert row["final_state"] == {
        "v": pytest.approx(state["v"], abs=1.0e-10),
        "rng_state": state["rng_state"],
    }
    assert row["parity_max_abs_diff"] == max(row["trace_max_abs_diff"], row["state_max_abs_diff"])
    assert 0.0 <= row["parity_max_abs_diff"] <= ATOL


def _expect_the_description(report: dict[str, Any]) -> None:
    """Check the workload, the claims and that a trace has the digest of Python where it has no difference."""
    assert report["kernel"] == "escape_rate_exact_rc_hazard_lfsr16_batch"
    assert report["workload"] == {
        "n_steps": STEPS,
        "repeats": 7,
        "warmup_steps": 1_000,
        "current": 17.0,
        "initial_state": {"v": -64.0, "rng_state": SEED},
        "parameters": "complete non-default 9-double plus seeded LFSR16 native ABI",
        "trace_atol": ATOL,
    }
    expect_only_local_claims(report)
    native = [lane for lane in report["measured_order"] if lane != "python"]
    assert report["recommended_auto_backend"] == native[0]
    lanes = report["backends"]
    for lane in report["measured_order"]:
        same = lanes[lane]["trace_sha256"] == lanes["python"]["trace_sha256"]
        assert same is (lanes[lane]["trace_max_abs_diff"] == 0.0)


@pytest.fixture(scope="module")
def host(tmp_path_factory: pytest.TempPathFactory) -> BenchmarkHost:
    """Lay out a host with every lane that the checkout or its compilers can give."""
    return benchmark_host(tmp_path_factory.mktemp("escape_rate"), "escape_rate")


@pytest.fixture(scope="module")
def measured(host: BenchmarkHost) -> ProgramRun:
    """Measure every lane that this host has, once."""
    return host.measure_what_is_here()


@pytest.fixture(scope="module")
def plain(tmp_path_factory: pytest.TempPathFactory) -> BenchmarkHost:
    """Lay out a host with Python only, for which a test builds a library."""
    root = tmp_path_factory.mktemp("escape_rate_plain")
    return benchmark_host(root, "escape_rate", without=("rust", "julia", "go", "mojo"))


def test_every_lane_of_the_host_draws_the_same_escapes(measured: ProgramRun) -> None:
    """Each lane has the events, the last voltage and the last register of the solution."""
    assert (measured.returncode, measured.errors) == (0, "")
    report = measured.written()
    order = expect_measured_lanes(measured)
    assert {"python", "rust"} <= set(order)
    for lane in order:
        row = report["backends"][lane]
        _expect_the_solution(row)
        assert len(row["samples_call_ms"]) == 7
        assert row["maximum_call_ms"] == max(row["samples_call_ms"])
    _expect_the_description(report)


def test_the_program_prints_what_it_wrote(measured: ProgramRun) -> None:
    """The text names the lanes in the measured order, each with its events and its last register."""
    events, state = _solution()
    report = measured.written()
    order = report["measured_order"]
    lines = measured.output.splitlines()
    assert lines[0] == "EscapeRate benchmark: 200000 steps x 7 repeats"
    for line, lane in zip(lines[1:], order, strict=False):
        assert line.split(":")[0].strip() == lane
        assert line.endswith(f"events={events}  rng={state['rng_state']}")
    assert f"Measured order: {', '.join(order)}" in lines
    assert f"Recommended auto backend: {report['recommended_auto_backend']}" in lines
    assert "Rust safety tests: PASS" in lines


def test_the_report_binds_its_sources_and_its_host(
    host: BenchmarkHost, measured: ProgramRun
) -> None:
    """The digests are those of the measured files, and the host is the one that the test finds."""
    expect_source_digests(host, measured, program.SOURCE_PATHS)
    expect_this_host(host, measured)


def test_the_safety_module_is_compiled_and_run(measured: ProgramRun) -> None:
    """The report keeps the end of the real test run."""
    safety = measured.written()["verification"]["rust_safety"]
    assert (safety["passed"], safety["returncode"]) == (True, 0)
    assert "src/sc_neurocore/accel/rust/safety/escape_rate.rs" in safety["command"]
    assert safety["output_tail"][-1].startswith("test result: ok. 7 passed; 0 failed;")


@pytest.mark.parametrize(
    ("change", "code", "agreement", "difference"),
    [
        ("events[0] = 1", 3, (False, True), 0.0),
        ("final.RNGState ^= 1", 3, (True, False), 0.0),
        ("trace[0] += 1.0e-9", 4, (True, True), 1.0e-9),
    ],
    ids=["one event more", "another last register", "another voltage"],
)
def test_a_library_that_differs_ends_the_program_with_the_code_of_the_difference(
    plain: BenchmarkHost,
    change: str,
    code: int,
    agreement: tuple[bool, bool],
    difference: float,
) -> None:
    """The number of the events, the register and the voltages are compared each on their own."""
    written = "staged := make([]float64, 2*n+2)"
    with plain.other_source("go", written, f"{change}\n\t{written}"):
        plain.build_library("go")
    run = plain.run("--allow-unavailable-backends")
    assert run.returncode == code
    row = run.written()["backends"]["go"]
    assert (row["event_count_matches_python"], row["rng_state_matches_python"]) == agreement
    assert row["event_count"] == _solution()[0] + (not agreement[0])
    assert row["trace_max_abs_diff"] == pytest.approx(difference, abs=ATOL)
    assert row["state_max_abs_diff"] <= ATOL


def test_the_record_in_the_repository_holds_the_solution_and_its_sources() -> None:
    """The stored measurement has all five lanes, the same events and the sources of its commit."""
    path = REPOSITORY / "benchmarks/results" / RECORD
    assert str(REPOSITORY) not in path.read_text(encoding="utf-8")
    record = committed_record(RECORD)
    _expect_the_description(record)
    assert sorted(record["measured_order"]) == ["go", "julia", "mojo", "python", "rust"]
    for row in record["backends"].values():
        assert (row["available"], row["used"]) == (True, True)
        _expect_the_solution(row)
    assert record["verification"]["rust_safety"]["passed"] is True
    assert record["meta"]["single_cpu_pinned"] is True
    assert not committed_source_hash_failures(path, repo_root=REPOSITORY)
