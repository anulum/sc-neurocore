# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — the benchmark program of the Poisson generator, started as a user starts it
"""What ``benchmarks/bench_model_poisson.py`` measures, records and refuses, and the record in the repository."""

from __future__ import annotations

import hashlib
import math
from functools import cache
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from benchmarks import bench_model_poisson as program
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

RECORD = "local_python_2026-07-14_poisson_lfsr16.json"
STEPS = 200_000
SEED = 0x1234


@cache
def _stream() -> tuple[npt.NDArray[np.uint8], int]:
    """Return the events and the last register: at 250 Hz a bin of 1 ms has an event with 1 - exp(-1/4)."""
    registers = lfsr16_registers(SEED, STEPS)
    events = registers <= (1.0 - math.exp(-0.25)) * PERIOD
    return events.astype(np.uint8), int(registers[-1])


def _expect_the_stream(row: dict[str, Any]) -> None:
    """Check a lane against the independent stream."""
    events, register = _stream()
    assert row["event_count"] == np.count_nonzero(events)
    assert row["event_count_matches_python"] is True
    assert row["event_sha256"] == hashlib.sha256(events.tobytes()).hexdigest()
    assert (row["event_mismatch_count"], row["parity_max_abs_diff"]) == (0, 0.0)
    assert row["event_stream_matches_python"] is True
    assert row["final_state"] == {"rng_state": register}
    assert row["rng_state_matches_python"] is True


def _expect_the_description(report: dict[str, Any]) -> None:
    """Check the workload, the claims and the order of the dispatcher."""
    assert report["workload"] == {
        "n_steps": STEPS,
        "repeats": 7,
        "warmup_steps": 1_000,
        "rate_hz": 250.0,
        "dt_ms": 1.0,
        "rate_override": -1.0,
        "initial_state": {"rng_state": SEED},
        "parameters": "complete rate/dt plus seeded LFSR16 native ABI",
    }
    assert report["kernel"] == "poisson_binary_bin_lfsr16_batch"
    expect_only_local_claims(report)
    assert report["auto_backend_order"] == ["rust", "mojo", "go", "julia", "python"]
    assert report["recommended_auto_backend"] == "rust"
    native = [lane for lane in report["measured_order"] if lane != "python"]
    assert report["fastest_measured_native_backend"] == native[0]


@pytest.fixture(scope="module")
def host(tmp_path_factory: pytest.TempPathFactory) -> BenchmarkHost:
    """Lay out a host with every lane that the checkout or its compilers can give."""
    return benchmark_host(tmp_path_factory.mktemp("poisson"), "poisson")


@pytest.fixture(scope="module")
def measured(host: BenchmarkHost) -> ProgramRun:
    """Measure every lane that this host has, once."""
    return host.measure_what_is_here()


def test_every_lane_of_the_host_draws_the_same_events(measured: ProgramRun) -> None:
    """Each lane gives the events and the last register of the generator polynomial."""
    assert (measured.returncode, measured.errors) == (0, "")
    report = measured.written()
    order = expect_measured_lanes(measured)
    assert {"python", "rust"} <= set(order)
    for lane in order:
        _expect_the_stream(report["backends"][lane])
        assert len(report["backends"][lane]["samples_call_ms"]) == 7
    _expect_the_description(report)


def test_the_program_prints_what_it_wrote(measured: ProgramRun) -> None:
    """The text names the lanes in the measured order, each with its events and its last register."""
    events, register = _stream()
    lines = measured.output.splitlines()
    assert lines[0] == "Poisson benchmark: 200000 steps x 7 repeats"
    order = measured.written()["measured_order"]
    assert [line.split(":")[0].strip() for line in lines[1 : 1 + len(order)]] == order
    for line in lines[1 : 1 + len(order)]:
        assert line.endswith(f"mismatches=0  events={np.count_nonzero(events)}  rng={register}")
    assert f"Measured order: {', '.join(order)}" in lines
    assert "Production auto backend: rust" in lines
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
    assert "src/sc_neurocore/accel/rust/safety/poisson.rs" in safety["command"]
    assert safety["output_tail"][-1].startswith("test result: ok. 8 passed; 0 failed;")


@pytest.mark.parametrize(
    ("written", "instead", "events_agree"),
    [
        ("staged[index] = float64(event)", "staged[(index+1)%n] = float64(event)", False),
        ("float64(final.RNGState)", "float64(final.RNGState ^ 1)", True),
    ],
    ids=["an event in another bin", "another last register"],
)
def test_a_library_that_differs_ends_the_program_with_the_parity_code(
    tmp_path: Any, written: str, instead: str, events_agree: bool
) -> None:
    """The events and the register are compared each on their own, and the count is right in both cases."""
    host = benchmark_host(tmp_path, "poisson", without=("rust", "julia", "go", "mojo"))
    with host.other_source("go", written, instead):
        host.build_library("go")
    run = host.run("--allow-unavailable-backends")
    assert run.returncode == 3
    row = run.written()["backends"]["go"]
    events, register = _stream()
    assert row["event_count"] == np.count_nonzero(events)
    assert row["event_count_matches_python"] is True
    assert row["event_stream_matches_python"] is events_agree
    moved = 0 if events_agree else int(np.count_nonzero(np.roll(events, 1) != events))
    assert row["event_mismatch_count"] == moved
    assert row["rng_state_matches_python"] is not events_agree
    assert row["final_state"] == {"rng_state": register ^ 1 if events_agree else register}
    assert f"mismatches={moved}" in run.output


def test_the_record_in_the_repository_holds_the_stream_and_its_sources() -> None:
    """The stored measurement has all five lanes, the same events and the sources of its commit."""
    path = REPOSITORY / "benchmarks/results" / RECORD
    assert str(REPOSITORY) not in path.read_text(encoding="utf-8")
    record = committed_record(RECORD)
    _expect_the_description(record)
    assert sorted(record["measured_order"]) == ["go", "julia", "mojo", "python", "rust"]
    for row in record["backends"].values():
        assert (row["available"], row["used"]) == (True, True)
        _expect_the_stream(row)
    assert record["verification"]["rust_safety"]["passed"] is True
    assert record["meta"]["single_cpu_pinned"] is True
    assert not committed_source_hash_failures(path, repo_root=REPOSITORY)
