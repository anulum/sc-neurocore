# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — the benchmark program of the quadratic integrate-and-fire neuron, started as a user starts it
"""What ``benchmarks/bench_model_quadratic_if.py`` measures, records and refuses, and the record in the repository."""

from __future__ import annotations

import hashlib
import math
from functools import cache
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from benchmarks import bench_model_quadratic_if as program
from tests.benchmark_program import BenchmarkHost, ProgramRun, benchmark_host
from tests.benchmark_program_reports import (
    committed_record,
    expect_measured_lanes,
    expect_source_digests,
    expect_this_host,
)
from tests.studio_linked_installation import REPOSITORY
from tools.benchmark_evidence_gate import committed_source_hash_failures

RECORD = "local_python_2026-06-16_quadratic_if_exact_flow.json"
STEPS = 100_000
ATOL = 2.0e-12


@cache
def _flow() -> tuple[npt.NDArray[np.uint8], float]:
    """Return the events and the last voltage from the closed solution, one interval after the other.

    From the voltage u at a constant drive I the solution is r tan(atan(u / r) + r t) with r = sqrt(I), here for I = 5 and
    steps of 0.05. The neuron starts at -1, fires at 31/3 and starts again at -3 in the same step.
    """
    root = math.sqrt(5.0)
    apex = math.atan(31.0 / 3.0 / root)
    events = np.zeros(STEPS, dtype=np.uint8)
    start, step = math.atan(-1.0 / root), 0
    while True:
        interval = math.ceil((apex - start) / (root * 0.05))
        if step + interval > STEPS:
            return events, root * math.tan(start + root * 0.05 * (STEPS - step))
        step += interval
        events[step - 1] = 1
        start = math.atan(-3.0 / root)


def _expect_the_flow(row: dict[str, Any]) -> None:
    """Check a lane against the solution in closed form."""
    events, voltage = _flow()
    assert row["event_count"] == np.count_nonzero(events)
    assert row["event_vector_matches_python"] is True
    assert row["event_sha256"] == hashlib.sha256(events.tobytes()).hexdigest()
    assert 0.0 <= row["parity_max_abs_diff"] <= ATOL
    # At most one interval of 21 steps adds up rounding errors, because the reset is exact.
    assert row["final_state"] == {"v": pytest.approx(voltage, abs=1.0e-12)}


def _expect_the_description(report: dict[str, Any]) -> None:
    """Check the workload, and that equal traces have equal digests and other ones have not."""
    assert report["workload"] == {
        "n_steps": STEPS,
        "repeats": 7,
        "current": 5.0,
        "parameters": (
            "Latham 2000 normalized source profile; v=-1, reset=-3, "
            "apex=31/3, dt=.05; exact held-current Riccati flow"
        ),
        "trace_atol": ATOL,
    }
    assert report["schema_version"] == "sc-neurocore.polyglot-benchmark.v1"
    assert report["kernel"] == "quadratic_if_latham_2000_exact_complete_packet"
    reference = report["backends"]["python"]["voltage_sha256"]
    for lane in report["measured_order"]:
        row = report["backends"][lane]
        assert (row["voltage_sha256"] == reference) is (row["parity_max_abs_diff"] == 0.0)


@pytest.fixture(scope="module")
def host(tmp_path_factory: pytest.TempPathFactory) -> BenchmarkHost:
    """Lay out a host with every lane that the checkout or its compilers can give."""
    return benchmark_host(tmp_path_factory.mktemp("quadratic_if"), "quadratic_if")


@pytest.fixture(scope="module")
def measured(host: BenchmarkHost) -> ProgramRun:
    """Measure every lane that this host has, once."""
    return host.measure_what_is_here()


@pytest.fixture(scope="module")
def plain(tmp_path_factory: pytest.TempPathFactory) -> BenchmarkHost:
    """Lay out a host with Python only, for which a test builds a changed library."""
    root = tmp_path_factory.mktemp("quadratic_if_plain")
    return benchmark_host(root, "quadratic_if", without=("rust", "julia", "go", "mojo"))


def test_every_lane_of_the_host_follows_the_exact_flow(measured: ProgramRun) -> None:
    """Each lane fires in the steps of the closed form and ends at its voltage."""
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
    assert lines[0] == "Quadratic IF benchmark: 100000 steps x 7 repeats"
    for line, lane in zip(lines[1:], order, strict=False):
        difference = report["backends"][lane]["parity_max_abs_diff"]
        assert line.split(":")[0].strip() == lane
        assert line.endswith(f"max|delta|={difference:.3e}  events={_flow()[0].sum()}")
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
    assert safety["command"].endswith("accel/rust/Cargo.toml quadratic_if::tests")
    assert any(
        line.startswith("test result: ok. 9 passed; 0 failed;") for line in safety["output_tail"]
    )


@pytest.mark.parametrize(
    ("written", "changed", "code", "difference"),
    [
        (
            "copy(unsafe.Slice((*uint8)(unsafe.Pointer(events)), n), eventTrace)",
            "eventTrace = append(eventTrace[n-1:], eventTrace[:n-1]...)\n\t\t{written}",
            3,
            0.0,
        ),
        (
            "copy(stagedVoltage, trace)",
            "{written}\n\tstagedVoltage[0] += 1.0e-9",
            4,
            1.0e-9,
        ),
    ],
    ids=["events one step later", "another voltage"],
)
def test_a_library_that_differs_ends_the_program_with_the_code_of_the_difference(
    plain: BenchmarkHost, written: str, changed: str, code: int, difference: float
) -> None:
    """The steps of the events and the voltages are compared each on their own."""
    with plain.other_source("go", written, changed.format(written=written)):
        plain.build_library("go")
    run = plain.run("--allow-unavailable-backends")
    assert run.returncode == code
    row = run.written()["backends"]["go"]
    assert row["event_count"] == np.count_nonzero(_flow()[0])
    assert row["event_vector_matches_python"] is (code == 4)
    assert row["parity_max_abs_diff"] == pytest.approx(difference, abs=ATOL)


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
