# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — the benchmark program of the McCulloch-Pitts neuron, started as a user starts it
"""What ``benchmarks/bench_model_mcculloch_pitts.py`` measures, records and refuses, and the record in the repository."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from benchmarks import bench_model_mcculloch_pitts as program
from tests.benchmark_program import LIBRARY_LANES, BenchmarkHost, ProgramRun, benchmark_host
from tests.benchmark_program_reports import (
    committed_record,
    expect_binary_digests,
    expect_measured_lanes,
    expect_source_digests,
    expect_this_host,
)
from tests.studio_linked_installation import REPOSITORY
from tools.benchmark_evidence_gate import committed_source_hash_failures

RECORD = "local_python_2026-07-14_mcculloch_pitts.json"
ROWS = 200_000


def _workload() -> tuple[npt.NDArray[np.int64], npt.NDArray[np.bool_]]:
    """Return the counts 0 to 15 in turn with one maximum at the end, and inhibition in every eleventh row."""
    counts = np.tile(np.arange(16, dtype=np.int64), ROWS // 16)
    counts[-1] = np.iinfo(np.int32).max
    inhibited = np.zeros(ROWS, dtype=np.bool_)
    inhibited[::11] = True
    return counts, inhibited


def _expect_the_rule(row: dict[str, Any]) -> None:
    """Check a lane against the rule: at least seven excitatory afferents and no inhibitory one."""
    counts, inhibited = _workload()
    events = np.logical_and(counts > 6, np.logical_not(inhibited)).astype(np.uint8)
    assert row["event_count"] == np.count_nonzero(events)
    assert row["event_count_matches_python"] is True
    assert row["trace_sha256"] == hashlib.sha256(events.tobytes()).hexdigest()
    assert (row["trace_mismatch_count"], row["trace_matches_python"]) == (0, True)


def _expect_the_workload(workload: dict[str, Any]) -> None:
    """Check the description of the workload and the digests of its two inputs."""
    counts, inhibited = _workload()
    assert workload == {
        "n_rows": ROWS,
        "repeats": 7,
        "warmup_rows": 1_000,
        "theta": 7,
        "input_pattern": "count=index mod 16 with final int32 max; inhibition on index mod 11 zero",
        "excitatory_counts_sha256": hashlib.sha256(counts.astype("<i8").tobytes()).hexdigest(),
        "inhibitory_flags_sha256": hashlib.sha256(inhibited.tobytes()).hexdigest(),
    }


def _expect_the_order(report: dict[str, Any], order: list[str]) -> None:
    """Check that the recommended order is the measured one of the native lanes with Python at its end."""
    native = [lane for lane in order if lane != "python"]
    assert report["auto_backend_order"] == [*native, "python"]
    assert report["recommended_auto_backend"] == native[0]
    assert report["fastest_measured_native_backend"] == native[0]


@pytest.fixture(scope="module")
def host(tmp_path_factory: pytest.TempPathFactory) -> BenchmarkHost:
    """Lay out a host with every lane that the checkout or its compilers can give."""
    return benchmark_host(tmp_path_factory.mktemp("mcculloch_pitts"), "mcculloch_pitts")


@pytest.fixture(scope="module")
def measured(host: BenchmarkHost) -> ProgramRun:
    """Measure every lane that this host has, once."""
    return host.measure_what_is_here()


@pytest.fixture
def damaged(tmp_path: Path) -> BenchmarkHost:
    """Lay out a host whose Go and Mojo libraries were not copied completely and which has no Julia."""
    host = benchmark_host(tmp_path, "mcculloch_pitts", without=("julia",))
    for lane in ("go", "mojo"):
        host.damage_library(lane)
    return host


def test_every_lane_of_the_host_computes_the_rule(
    host: BenchmarkHost, measured: ProgramRun
) -> None:
    """The engine, Julia and both libraries give the events that the definition of the neuron asks for."""
    assert (measured.returncode, measured.errors) == (0, "")
    report = measured.written()
    order = expect_measured_lanes(measured)
    present = {lane for lane in LIBRARY_LANES if host.has_library(lane)}
    assert set(order) - {"julia"} == {"python", "rust"} | present
    for lane in order:
        _expect_the_rule(report["backends"][lane])
        assert len(report["backends"][lane]["samples_call_ms"]) == 7
    _expect_the_order(report, order)


def test_the_report_describes_its_workload_and_claims_no_speed(measured: ProgramRun) -> None:
    """The inputs are bound by their digests and the timings are marked as local ones."""
    report = measured.written()
    _expect_the_workload(report["workload"])
    assert report["schema_version"] == "sc-neurocore.polyglot-benchmark.v1"
    assert report["kernel"] == "mcculloch_pitts_absolute_inhibition_batch"
    assert report["evidence_class"] == "local_regression_single_cpu_affinity_non_exclusive"
    assert report["production_speed_claim"] is False
    assert report["hardware_measurement_claimed"] is False


def test_the_report_binds_the_files_that_were_measured(
    host: BenchmarkHost, measured: ProgramRun
) -> None:
    """Sources and libraries are named with the digests of the files on this host."""
    expect_source_digests(host, measured, program.SOURCE_PATHS)
    expect_binary_digests(host, measured)


def test_the_report_describes_the_host(host: BenchmarkHost, measured: ProgramRun) -> None:
    """Processor, binding and the versions of the tools are the ones that the test finds."""
    expect_this_host(host, measured)
    assert measured.written()["meta"]["exclusive_cpu_isolation_claimed"] is False


def test_the_safety_module_is_compiled_and_run(measured: ProgramRun) -> None:
    """The report keeps the end of the real test run."""
    safety = measured.written()["verification"]["rust_safety"]
    assert (safety["passed"], safety["returncode"]) == (True, 0)
    assert "src/sc_neurocore/accel/rust/safety/mcculloch_pitts.rs" in safety["command"]
    assert safety["output_tail"][-1].startswith("test result: ok. 9 passed; 0 failed;")


def test_libraries_that_do_not_load_are_reported_and_not_used(damaged: BenchmarkHost) -> None:
    """With both flags a host with one engine and no bound processor still gets a report."""
    run = damaged.run("--allow-unpinned", "--allow-unavailable-backends", pinned=False)
    assert (run.returncode, run.errors) == (0, "")
    report = run.written()
    assert set(expect_measured_lanes(run)) == {"python", "rust"}
    _expect_the_order(report, ["rust", "python"])
    reasons = {
        "julia": "juliacall or Julia module unavailable",
        "go": "compiled Go library unavailable",
        "mojo": "compiled Mojo library unavailable",
    }
    for lane, reason in reasons.items():
        assert report["backends"][lane] == {
            "available": False,
            "used": False,
            "unavailable_reason": reason,
        }
    expect_this_host(damaged, run)
    expect_binary_digests(damaged, run)


def test_a_library_that_moves_an_event_ends_the_program_with_the_parity_code(
    damaged: BenchmarkHost,
) -> None:
    """A Go library that answers each row with the event of the row before keeps the count, but not the trace."""
    moved = "events = append(events[n-1:], events[:n-1]...)\n\t\tcopy(destination, events)"
    with damaged.other_source("go", "copy(destination, events)", moved):
        damaged.build_library("go")
    run = damaged.run("--allow-unavailable-backends")
    assert run.returncode == 3
    assert run.output == "Five-backend McCulloch-Pitts parity failed\n"
    row = run.written()["backends"]["go"]
    counts, inhibited = _workload()
    events = np.logical_and(counts > 6, np.logical_not(inhibited)).astype(np.uint8)
    assert row["trace_mismatch_count"] == np.count_nonzero(np.roll(events, 1) != events)
    assert row["trace_matches_python"] is False
    assert row["event_count_matches_python"] is True


def test_the_record_in_the_repository_holds_the_rule_and_its_sources() -> None:
    """The stored measurement has all five lanes, the same events and the sources of its commit."""
    path = REPOSITORY / "benchmarks/results" / RECORD
    assert str(REPOSITORY) not in path.read_text(encoding="utf-8")
    record = committed_record(RECORD)
    assert record["schema_version"] == "sc-neurocore.polyglot-benchmark.v1"
    assert record["kernel"] == "mcculloch_pitts_absolute_inhibition_batch"
    assert record["evidence_class"] == "local_regression_single_cpu_affinity_non_exclusive"
    assert record["production_speed_claim"] is False
    assert record["hardware_measurement_claimed"] is False
    _expect_the_workload(record["workload"])
    order = record["measured_order"]
    assert sorted(order) == ["go", "julia", "mojo", "python", "rust"]
    _expect_the_order(record, order)
    for row in record["backends"].values():
        assert (row["available"], row["used"]) == (True, True)
        _expect_the_rule(row)
    assert record["verification"]["rust_safety"]["passed"] is True
    assert record["meta"]["single_cpu_pinned"] is True
    assert record["meta"]["exclusive_cpu_isolation_claimed"] is False
    assert committed_source_hash_failures(path, repo_root=REPOSITORY) == []
    binaries = record["binary_hashes"]
    assert set(binaries) == {"rust_extension", "go_shared_library", "mojo_shared_library"}
    for binary in binaries.values():
        assert len(binary["sha256"]) == 64
        assert binary["size_bytes"] > 0
        assert binary["path"]
