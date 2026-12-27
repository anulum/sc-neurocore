# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — the benchmark program of the exponential integrate-and-fire neuron, started as a user starts it
"""What ``benchmarks/bench_model_expif.py`` measures and records, and the record in the repository."""

from __future__ import annotations

import hashlib
import math
from functools import cache
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from benchmarks import bench_model_expif as program
from tests.benchmark_program import BenchmarkHost, ProgramRun, benchmark_host
from tests.benchmark_program_reports import (
    committed_record,
    expect_measured_lanes,
    expect_source_digests,
    expect_this_host,
)
from tests.studio_linked_installation import REPOSITORY
from tools.benchmark_evidence_gate import committed_source_hash_failures

RECORD = "bench_expif.json"
STEPS = 100_000
ATOL = 5.0e-8

#: The refractory time of 1.7 ms in steps of 0.01 ms.
CLAMPED = 170


def _slope(v: float) -> float:
    """Return the slope of Fourcaud-Trocme et al. (2003) at the current 50, with voltages up to the handoff -30."""
    bounded = min(v, -30.0)
    return (-(bounded + 65.0) + 3.48 * math.exp((bounded + 59.9) / 3.48) + 50.0) / 10.0


@cache
def _solution() -> tuple[npt.NDArray[np.uint8], dict[str, float]]:
    """Return the events and the last state of the workload, with the scheme of Heun written out here."""
    events = np.zeros(STEPS, dtype=np.uint8)
    v, clamped = -65.0, 0
    for step in range(STEPS):
        if clamped:
            clamped -= 1
            continue
        first = _slope(v)
        v += 0.005 * (first + _slope(v + 0.01 * first))
        if v >= -30.0:
            v, clamped = -68.0, CLAMPED
            events[step] = 1
    return events, {"v": v, "refractory_remaining": clamped * 0.01}


def _expect_the_solution(row: dict[str, Any]) -> None:
    """Check a lane against the scheme that this module writes out."""
    events, state = _solution()
    assert row["event_count"] == np.count_nonzero(events)
    assert row["event_sha256"] == hashlib.sha256(events.tobytes()).hexdigest()
    assert row["events_match_python"] is True
    assert row["final_state"] == {
        name: pytest.approx(value, abs=1.0e-9) for name, value in state.items()
    }
    assert 0.0 <= row["voltage_parity_max_abs_diff"] <= ATOL
    assert 0.0 <= row["refractory_parity_max_abs_diff"] <= ATOL


def _expect_the_description(report: dict[str, Any]) -> None:
    """Check the workload, and that a trace has the digest of Python where it has no difference."""
    assert report["schema_version"] == "sc-neurocore.polyglot-benchmark.v1"
    assert report["kernel"] == "expif_fourcaud_trocme_2003_complete"
    assert report["workload"] == {
        "n_steps": STEPS,
        "repeats": 7,
        "current": 50.0,
        "parameters": (
            "Fourcaud-Trocme 2003 source factory; -30 mV handoff; "
            "0.01 ms zero-noise Heun RK2 specialization; 1.7 ms refractory"
        ),
        "analytical_tail_ms": pytest.approx(10.0 * math.exp(-29.9 / 3.48), rel=1.0e-12),
        "trace_atol": ATOL,
    }
    lanes = report["backends"]
    for lane in report["measured_order"]:
        for trace in ("voltage", "refractory"):
            same = lanes[lane][f"{trace}_sha256"] == lanes["python"][f"{trace}_sha256"]
            assert same is (lanes[lane][f"{trace}_parity_max_abs_diff"] == 0.0)


@pytest.fixture(scope="module")
def host(tmp_path_factory: pytest.TempPathFactory) -> BenchmarkHost:
    """Lay out a host with every lane that the checkout or its compilers can give."""
    return benchmark_host(tmp_path_factory.mktemp("expif"), "expif")


@pytest.fixture(scope="module")
def measured(host: BenchmarkHost) -> ProgramRun:
    """Measure every lane that this host has, once."""
    return host.measure_what_is_here()


@pytest.fixture(scope="module")
def plain(tmp_path_factory: pytest.TempPathFactory) -> BenchmarkHost:
    """Lay out a host with Python only, for which a test builds a library."""
    root = tmp_path_factory.mktemp("expif_plain")
    return benchmark_host(root, "expif", without=("rust", "julia", "go", "mojo"))


def test_every_lane_of_the_host_follows_the_equation(measured: ProgramRun) -> None:
    """Each lane has the events and the last state of the scheme."""
    assert (measured.returncode, measured.errors) == (0, "")
    report = measured.written()
    order = expect_measured_lanes(measured)
    assert {"python", "rust"} <= set(order)
    for lane in order:
        _expect_the_solution(report["backends"][lane])
    _expect_the_description(report)


def test_the_program_prints_what_it_wrote(measured: ProgramRun) -> None:
    """The text names the lanes in the measured order, each with its two differences and its events."""
    report = measured.written()
    order = report["measured_order"]
    lines = measured.output.splitlines()
    assert lines[0] == "ExpIF benchmark: 100000 steps x 7 repeats"
    for line, lane in zip(lines[1:], order, strict=False):
        row = report["backends"][lane]
        voltage = f"max|dv|={row['voltage_parity_max_abs_diff']:.3e}"
        refractory = f"max|dr|={row['refractory_parity_max_abs_diff']:.3e}"
        assert line.split(":")[0].strip() == lane
        assert line.endswith(f"{voltage}  {refractory}  events=182")
    assert f"Measured order: {', '.join(order)}" in lines


def test_the_report_binds_its_sources_and_its_host(
    host: BenchmarkHost, measured: ProgramRun
) -> None:
    """The digests are those of the measured files, and the host is the one that the test finds."""
    expect_source_digests(host, measured, program.SOURCE_PATHS)
    expect_this_host(host, measured)


@pytest.mark.parametrize(
    ("change", "code", "voltage", "refractory"),
    [
        ("events[0] = 1", 3, 0.0, 0.0),
        ("events = append(events[1:], events[0])", 3, 0.0, 0.0),
        ("voltage[0] += 1.0e-6", 4, 1.0e-6, 0.0),
        ("refractory[0] += 1.0e-6", 4, 0.0, 1.0e-6),
    ],
    ids=["one event more", "events one step earlier", "another voltage", "another refractory time"],
)
def test_a_library_that_differs_ends_the_program_with_the_code_of_the_difference(
    plain: BenchmarkHost, change: str, code: int, voltage: float, refractory: float
) -> None:
    """The steps of the events and both traces are compared each on their own."""
    written = "voltageDestination := unsafe.Slice((*float64)(unsafe.Pointer(voltageOutput)), n+1)"
    with plain.other_source("go", written, f"{change}\n\t{written}"):
        plain.build_library("go")
    run = plain.run("--allow-unavailable-backends")
    assert run.returncode == code
    row = run.written()["backends"]["go"]
    assert row["events_match_python"] is (code == 4)
    assert row["voltage_parity_max_abs_diff"] == pytest.approx(voltage, abs=1.0e-9)
    assert row["refractory_parity_max_abs_diff"] == pytest.approx(refractory, abs=1.0e-9)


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
    assert record["meta"]["single_cpu_pinned"] is True
    assert not committed_source_hash_failures(path, repo_root=REPOSITORY)
