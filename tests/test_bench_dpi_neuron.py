# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — the benchmark program of the DPI silicon neuron, started as a user starts it
"""What ``benchmarks/bench_model_dpi_neuron.py`` measures, records and refuses, and the record in the repository."""

from __future__ import annotations

import json
from functools import cache
from typing import Any

import pytest

from benchmarks import bench_model_dpi_neuron as program
from tests.benchmark_program import BenchmarkHost, ProgramRun, benchmark_host
from tests.benchmark_program_reports import (
    committed_record,
    expect_measured_lanes,
    expect_source_digests,
    expect_this_host,
)
from tests.cosim_reference_dpi_neuron import _dpi_neuron_driven_euler_features
from tests.studio_linked_installation import REPOSITORY
from tools.benchmark_evidence_gate import committed_source_hash_failures

RECORD = "local_python_2026-12-15_dpi_neuron_circuit.json"
STATES = ("i_mem", "i_ahp", "refractory_time")
ATOL = 5.0e-13


@cache
def _reference() -> dict[str, float]:
    """Solve the published equations with the second derivation of the co-simulation tests."""
    return _dpi_neuron_driven_euler_features(current=5.0, dt=0.1, steps=100_000)


def _expect_the_equations(row: dict[str, Any]) -> None:
    """Check a lane against the second derivation and against the events of the stored measurement."""
    reference = _reference()
    assert row["event_count"] == reference["spike_count"]
    assert row["event_count_matches_python"] is True
    assert row["event_trace_matches_python"] is True
    assert set(row["parity_max_abs_diff_by_state"]) == set(STATES)
    assert row["parity_max_abs_diff"] == max(row["parity_max_abs_diff_by_state"].values())
    assert 0.0 <= row["parity_max_abs_diff"] <= ATOL
    expected = {name: pytest.approx(reference[f"final.{name}"], abs=1.0e-9) for name in STATES}
    assert row["final_state"] == expected
    recorded = committed_record(RECORD)["backends"]["python"]["trace_sha256"]["events_u8"]
    assert row["trace_sha256"]["events_u8"] == recorded


def _expect_the_description(report: dict[str, Any]) -> None:
    """Check the workload, and that a state has the digest of Python where it has no difference."""
    assert report["workload"] == {
        "n_steps": 100_000,
        "repeats": 7,
        "current": 5.0,
        "parameters": (
            "DPI factory defaults; Indiveri-Stefanini-Chicca 2010 Eqs. (2)-(3); "
            "simultaneous explicit Euler; post-update threshold and refractory pulse"
        ),
        "state_atol": ATOL,
    }
    assert report["schema_version"] == "sc-neurocore.polyglot-benchmark.v1"
    assert report["kernel"] == "dpi_neuron_indiveri_2010_eq2_eq3_euler_constant_current"
    assert report["dispatcher_order"] == ["go", "julia", "mojo", "rust", "python"]
    reference = report["backends"]["python"]["trace_sha256"]
    for lane in report["measured_order"]:
        row = report["backends"][lane]
        assert set(row["trace_sha256"]) == {f"{name}_le_f64" for name in STATES} | {"events_u8"}
        for name in STATES:
            same = row["trace_sha256"][f"{name}_le_f64"] == reference[f"{name}_le_f64"]
            assert same is (row["parity_max_abs_diff_by_state"][name] == 0.0)


@pytest.fixture(scope="module")
def host(tmp_path_factory: pytest.TempPathFactory) -> BenchmarkHost:
    """Lay out a host with every lane that the checkout or its compilers can give."""
    return benchmark_host(tmp_path_factory.mktemp("dpi_neuron"), "dpi_neuron")


@pytest.fixture(scope="module")
def measured(host: BenchmarkHost) -> ProgramRun:
    """Measure every lane that this host has, once."""
    return host.measure_what_is_here()


@pytest.fixture(scope="module")
def plain(tmp_path_factory: pytest.TempPathFactory) -> BenchmarkHost:
    """Lay out a host with Python only, for which a test builds a library."""
    root = tmp_path_factory.mktemp("dpi_neuron_plain")
    return benchmark_host(root, "dpi_neuron", without=("rust", "julia", "go", "mojo"))


def test_every_lane_of_the_host_follows_the_published_equations(measured: ProgramRun) -> None:
    """Each lane has the events and the last three states of the second derivation."""
    assert (measured.returncode, measured.errors) == (0, "")
    report = measured.written()
    order = expect_measured_lanes(measured)
    assert {"python", "rust"} <= set(order)
    for lane in order:
        _expect_the_equations(report["backends"][lane])
    _expect_the_description(report)


def test_the_program_prints_what_it_wrote(measured: ProgramRun) -> None:
    """The text names the lanes in the measured order, each with its difference and its events."""
    report = measured.written()
    order = report["measured_order"]
    lines = measured.output.splitlines()
    assert lines[0] == "DPI benchmark: 100000 steps x 7 repeats"
    for line, lane in zip(lines[1:], order, strict=False):
        difference = report["backends"][lane]["parity_max_abs_diff"]
        assert line.split(":")[0].strip() == lane
        assert line.endswith(f"max abs delta={difference:.3e}  events=210")
    assert f"Measured order: {', '.join(order)}" in lines
    assert "Rust safety tests: PASS" in lines


def test_the_report_binds_its_sources_and_its_host(
    host: BenchmarkHost, measured: ProgramRun
) -> None:
    """The digests are those of the measured files, and the host is the one that the test finds."""
    expect_source_digests(host, measured, program.SOURCE_PATHS)
    expect_this_host(host, measured)


def test_the_safety_module_is_run_and_its_text_names_no_folder_of_the_user(
    host: BenchmarkHost, measured: ProgramRun
) -> None:
    """The report keeps the end of the real test run of the crate without the place of the repository."""
    safety = measured.written()["verification"]["rust_safety"]
    assert (safety["passed"], safety["returncode"]) == (True, 0)
    assert safety["command"].endswith("accel/rust/Cargo.toml dpi_neuron::tests")
    assert any(
        line.startswith("test result: ok. 14 passed; 0 failed;") for line in safety["output_tail"]
    )
    assert str(host.repository) not in json.dumps(measured.written())


@pytest.mark.parametrize(
    ("change", "code", "agreement", "difference"),
    [
        ("events[0] = 1", 3, (False, False), 0.0),
        ("events = append(events[n-1:], events[:n-1]...)", 3, (True, False), 0.0),
        ("refractoryTrace[0] = 1.0e-9", 4, (True, True), 1.0e-9),
    ],
    ids=["one event more", "events one step later", "another refractory time"],
)
def test_a_library_that_differs_ends_the_program_with_the_code_of_the_difference(
    plain: BenchmarkHost,
    change: str,
    code: int,
    agreement: tuple[bool, bool],
    difference: float,
) -> None:
    """The number of the events, their steps and the states are compared each on their own."""
    written = "stagedIMem := append(iMemTrace, final.IMem)"
    with plain.other_source("go", written, f"{change}\n\t{written}"):
        plain.build_library("go")
    run = plain.run("--allow-unavailable-backends")
    assert run.returncode == code
    row = run.written()["backends"]["go"]
    matches = (row["event_count_matches_python"], row["event_trace_matches_python"])
    assert matches == agreement
    assert row["event_count"] == _reference()["spike_count"] + (not agreement[0])
    by_state = row["parity_max_abs_diff_by_state"]
    assert by_state["refractory_time"] == difference
    assert max(by_state["i_mem"], by_state["i_ahp"]) <= ATOL


def test_the_record_in_the_repository_holds_the_equations_and_its_sources() -> None:
    """The stored measurement has all five lanes, the same events and the sources of its commit."""
    path = REPOSITORY / "benchmarks/results" / RECORD
    assert str(REPOSITORY) not in path.read_text(encoding="utf-8")
    record = committed_record(RECORD)
    _expect_the_description(record)
    assert sorted(record["measured_order"]) == ["go", "julia", "mojo", "python", "rust"]
    for row in record["backends"].values():
        assert (row["available"], row["used"]) == (True, True)
        _expect_the_equations(row)
    assert record["verification"]["rust_safety"]["passed"] is True
    hashes = record["source_hashes"]
    for source in program.SOURCE_PATHS:
        stem, suffix = source.rsplit(".", 1)
        assert hashes[stem][suffix] == hashes[source], source
    assert not committed_source_hash_failures(path, repo_root=REPOSITORY)
