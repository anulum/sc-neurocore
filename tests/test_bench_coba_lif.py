# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — the benchmark program of the conductance-based LIF neuron, started as a user starts it
"""What ``benchmarks/bench_model_coba_lif.py`` measures and records, and the record in the repository."""

from __future__ import annotations

from functools import cache
from typing import Any

import pytest

from benchmarks import bench_model_coba_lif as program
from tests.benchmark_program import BenchmarkHost, ProgramRun, benchmark_host
from tests.benchmark_program_reports import (
    committed_record,
    expect_measured_lanes,
    expect_only_local_claims,
    expect_source_digests,
    expect_this_host,
)
from tests.studio_linked_installation import REPOSITORY
from tools.benchmark_evidence_gate import committed_source_hash_failures

RECORD = "local_python_2026-06-18_coba_lif_rk4.json"
STEPS = 200_000
ATOL = 1.0e-13


def _slope(v: float, g_e: float, g_i: float) -> tuple[float, float, float]:
    """Return the slopes of Brette et al. (2007), Benchmark 1, with the parameters of the workload."""
    inward = 11.0 * (-61.0 - v) + g_e * (2.0 - v) + g_i * (-82.0 - v) + 650.0
    return inward / 190.0, -g_e / 4.5, -g_i / 11.0


@cache
def _solution() -> tuple[int, dict[str, float]]:
    """Return the events and the last state of the workload, with the Runge-Kutta scheme written out here."""
    v, g_e, g_i = -59.0, 1.25, 0.75
    clamped = 3
    events = 0
    h = 0.1
    for _ in range(STEPS):
        g_e += 0.15
        g_i += 0.07
        k1 = _slope(v, g_e, g_i)
        k2 = _slope(v + h / 2 * k1[0], g_e + h / 2 * k1[1], g_i + h / 2 * k1[2])
        k3 = _slope(v + h / 2 * k2[0], g_e + h / 2 * k2[1], g_i + h / 2 * k2[2])
        k4 = _slope(v + h * k3[0], g_e + h * k3[1], g_i + h * k3[2])
        moved = [h / 6 * (a + 2 * b + 2 * c + d) for a, b, c, d in zip(k1, k2, k3, k4, strict=True)]
        g_e += moved[1]
        g_i += moved[2]
        if clamped:
            v = -62.0
            clamped -= 1
        elif v + moved[0] >= -50.5:
            v = -62.0
            clamped = 37
            events += 1
        else:
            v += moved[0]
    return events, {"v": v, "g_e": g_e, "g_i": g_i, "refractory_time": clamped * h}


def _expect_the_solution(row: dict[str, Any]) -> None:
    """Check a lane against the scheme that this module writes out."""
    events, state = _solution()
    assert row["event_count"] == events
    assert row["event_count_matches_python"] is True
    assert row["final_state"] == {
        name: pytest.approx(value, abs=1.0e-9) for name, value in state.items()
    }
    assert row["parity_max_abs_diff"] == max(row["trace_max_abs_diff"], row["state_max_abs_diff"])
    assert 0.0 <= row["parity_max_abs_diff"] <= ATOL


def _expect_the_description(report: dict[str, Any]) -> None:
    """Check the workload, the claims and that a trace has the digest of Python where it has no difference."""
    assert report["kernel"] == "coba_lif_coupled_rk4_conductance_batch"
    assert report["workload"] == {
        "n_steps": STEPS,
        "repeats": 7,
        "warmup_steps": 1_000,
        "current": 650.0,
        "delta_ge": 0.15,
        "delta_gi": 0.07,
        "initial_state": {"v": -59.0, "g_e": 1.25, "g_i": 0.75, "refractory_time": 0.3},
        "parameters": "complete non-default 15-double native ABI configuration",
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
    return benchmark_host(tmp_path_factory.mktemp("coba_lif"), "coba_lif")


@pytest.fixture(scope="module")
def measured(host: BenchmarkHost) -> ProgramRun:
    """Measure every lane that this host has, once."""
    return host.measure_what_is_here()


@pytest.fixture(scope="module")
def plain(tmp_path_factory: pytest.TempPathFactory) -> BenchmarkHost:
    """Lay out a host with Python only, for which a test builds a library."""
    root = tmp_path_factory.mktemp("coba_lif_plain")
    return benchmark_host(root, "coba_lif", without=("rust", "julia", "go", "mojo"))


def test_every_lane_of_the_host_follows_the_equations(measured: ProgramRun) -> None:
    """Each lane has the events and the four last states of the scheme."""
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
    """The text names the lanes in the measured order, each with its difference and its events."""
    report = measured.written()
    order = report["measured_order"]
    lines = measured.output.splitlines()
    assert lines[0] == "COBA LIF benchmark: 200000 steps x 7 repeats"
    for line, lane in zip(lines[1:], order, strict=False):
        difference = report["backends"][lane]["parity_max_abs_diff"]
        assert line.split(":")[0].strip() == lane
        assert line.endswith(f"max|delta|={difference:.3e}  events={_solution()[0]}")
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
    assert "src/sc_neurocore/accel/rust/safety/coba_lif.rs" in safety["command"]
    assert safety["output_tail"][-1].startswith("test result: ok. 5 passed; 0 failed;")


@pytest.mark.parametrize(
    ("written", "instead", "code", "trace", "state"),
    [
        ("return C.int64_t(spikes)", "return C.int64_t(spikes + 1)", 3, 0.0, 0.0),
        ("copy(staged, trace)", "copy(staged, trace)\n\tstaged[0] += 1.0e-9", 4, 1.0e-9, 0.0),
        ("staged[n+1] = final.GE", "staged[n+1] = final.GE + 1.0e-9", 4, 0.0, 1.0e-9),
    ],
    ids=["one event more", "another voltage", "another last conductance"],
)
def test_a_library_that_differs_ends_the_program_with_the_code_of_the_difference(
    plain: BenchmarkHost, written: str, instead: str, code: int, trace: float, state: float
) -> None:
    """The number of the events, the voltages and the last state are compared each on their own."""
    with plain.other_source("go", written, instead):
        plain.build_library("go")
    run = plain.run("--allow-unavailable-backends")
    assert run.returncode == code
    row = run.written()["backends"]["go"]
    assert row["event_count"] == _solution()[0] + (code == 3)
    assert row["event_count_matches_python"] is (code == 4)
    assert row["trace_max_abs_diff"] == pytest.approx(trace, abs=ATOL)
    assert row["state_max_abs_diff"] == pytest.approx(state, abs=ATOL)


def test_the_record_in_the_repository_holds_the_solution_and_its_sources() -> None:
    """The stored measurement has all five lanes, the same events and the sources of its commit."""
    path = REPOSITORY / "benchmarks/results" / RECORD
    assert str(REPOSITORY) not in path.read_text(encoding="utf-8")
    record = committed_record(RECORD)
    _expect_the_description(record)
    assert sorted(record["measured_order"]) == ["go", "julia", "mojo", "python", "rust"]
    medians = [record["backends"][lane]["median_call_ms"] for lane in record["measured_order"]]
    assert medians == sorted(medians)
    for row in record["backends"].values():
        assert (row["available"], row["used"]) == (True, True)
        _expect_the_solution(row)
    assert record["verification"]["rust_safety"]["passed"] is True
    assert record["meta"]["single_cpu_pinned"] is True
    assert not committed_source_hash_failures(path, repo_root=REPOSITORY)
