# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — the benchmark program of the sigmoid rate unit, started as a user starts it
"""What ``benchmarks/bench_model_sigmoid_rate.py`` measures and records, and the record in the repository."""

from __future__ import annotations

import math
from typing import Any

import pytest

from benchmarks import bench_model_sigmoid_rate as program
from tests.benchmark_program import LIBRARY_LANES, BenchmarkHost, ProgramRun, benchmark_host
from tests.benchmark_program_rate_reports import expect_rate_host, expect_rate_order
from tests.benchmark_program_reports import committed_record
from tests.studio_linked_installation import REPOSITORY
from tools.benchmark_evidence_gate import committed_source_hash_failures

RECORD = "local_python_2026-07-14_sigmoid_rate.json"
ATOL = 5.0e-12


def _expect_the_relaxation(row: dict[str, Any], steps: int) -> None:
    """Check a lane against the closed relaxation from 0.25 to 1 / (1 + exp(-2 (3 - 1))) with the time constant 10."""
    target = 1.0 / (1.0 + math.exp(-4.0))
    final = target + (0.25 - target) * math.exp(-steps * 0.5 / 10.0)
    assert row["final_rate"] == pytest.approx(final, rel=0.0, abs=1.0e-11)
    assert row["final_rate_matches_python"] is True
    assert (row["trace_matches_python"], row["trace_mismatch_count"]) == (True, 0)
    assert 0.0 <= row["parity_max_abs_diff"] <= ATOL


def _expect_the_description(report: dict[str, Any], steps: int, repeats: int) -> None:
    """Check the workload, the promised parity and that equal traces have equal digests."""
    assert report["kernel"] == "sigmoid_rate_exact_relaxation_batch"
    assert report["workload"] == {
        "n_steps": steps,
        "repeats": repeats,
        "warmup_steps": min(steps, 1_000),
        "current": 3.0,
        "initial_state": {"r": 0.25, "tau": 10.0, "beta": 2.0, "theta": 1.0, "dt": 0.5},
    }
    assert report["parity_contract"]["absolute_tolerance"] == ATOL
    lanes = report["backends"]
    for lane in report["measured_order"]:
        same = lanes[lane]["trace_sha256"] == lanes["python"]["trace_sha256"]
        assert same is (lanes[lane]["parity_max_abs_diff"] == 0.0)


@pytest.fixture(scope="module")
def host(tmp_path_factory: pytest.TempPathFactory) -> BenchmarkHost:
    """Lay out a host with every lane that the checkout or its compilers can give."""
    return benchmark_host(tmp_path_factory.mktemp("sigmoid_rate"), "sigmoid_rate")


@pytest.fixture(scope="module")
def measured(host: BenchmarkHost) -> ProgramRun:
    """Measure every lane that this host has, once."""
    return host.measure_what_is_here()


def test_every_lane_of_the_host_relaxes_as_the_equation_does(
    host: BenchmarkHost, measured: ProgramRun
) -> None:
    """The engine, Julia and both libraries give the closed solution, and the report binds what was measured."""
    assert (measured.returncode, measured.errors) == (0, "")
    report = measured.written()
    order = expect_rate_order(report, repeats=5)
    present = {lane for lane in LIBRARY_LANES if host.has_library(lane)}
    assert set(order) - {"julia"} == {"python", "rust"} | present
    for lane in order:
        _expect_the_relaxation(report["backends"][lane], 200_000)
    _expect_the_description(report, 200_000, 5)
    expect_rate_host(host, measured, program.SOURCE_PATHS)
    assert measured.output.startswith("Wrote ")


def test_the_safety_module_is_compiled_and_run(measured: ProgramRun) -> None:
    """The report keeps the end of the real test run."""
    safety = measured.written()["verification"]["rust_safety"]
    assert (safety["passed"], safety["returncode"]) == (True, 0)
    assert "src/sc_neurocore/accel/rust/safety/sigmoid_rate.rs" in safety["command"]
    assert any(
        line.startswith("test result: ok. 8 passed; 0 failed;") for line in safety["output_tail"]
    )


def test_a_short_run_on_a_host_with_damaged_libraries_measures_the_rest(tmp_path: Any) -> None:
    """The sizes of the measurement are options, and a library that does not load is named as absent."""
    host = benchmark_host(tmp_path, "sigmoid_rate", without=("julia",))
    for lane in ("go", "mojo"):
        host.damage_library(lane)
    run = host.run(
        "--allow-unpinned",
        "--allow-unavailable-backends",
        "--steps",
        "40",
        "--repeats",
        "3",
        pinned=False,
    )
    assert (run.returncode, run.errors) == (0, "")
    report = run.written()
    assert expect_rate_order(report, repeats=3) == ["python", "rust"]
    for lane in ("python", "rust"):
        _expect_the_relaxation(report["backends"][lane], 40)
    for lane in ("julia", "go", "mojo"):
        assert report["backends"][lane] == {
            "available": False,
            "used": False,
            "unavailable_reason": f"{lane} runtime or artifact unavailable",
        }
    _expect_the_description(report, 40, 3)
    expect_rate_host(host, run, program.SOURCE_PATHS)


def test_the_record_in_the_repository_holds_the_relaxation_and_its_sources() -> None:
    """The stored measurement has all five lanes and the sources of its commit."""
    path = REPOSITORY / "benchmarks/results" / RECORD
    assert str(REPOSITORY) not in path.read_text(encoding="utf-8")
    record = committed_record(RECORD)
    assert len(expect_rate_order(record, repeats=5)) == 5
    for row in record["backends"].values():
        _expect_the_relaxation(row, 200_000)
    _expect_the_description(record, 200_000, 5)
    assert record["verification"]["rust_safety"]["passed"] is True
    assert record["meta"]["single_cpu_pinned"] is True
    assert not committed_source_hash_failures(path, repo_root=REPOSITORY)
    binaries = record["binary_hashes"]
    assert set(binaries) == {"rust_extension", "go_shared_library", "mojo_shared_library"}
    for binary in binaries.values():
        assert len(binary["sha256"]) == 64
        assert binary["size_bytes"] > 0
        assert binary["path"]
