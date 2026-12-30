# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the benchmark programs of two conductance models

"""Start the benchmarks of the Hodgkin-Huxley and the Connor-Stevens neuron as their user does.

These programs measure Go and Julia through the command of the language: each runs the maintained source with a small
driver of the program. So a host lacks those lanes when it lacks the commands, and the engine and the Mojo library stand
for the other two.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Mapping
from functools import cache
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from benchmarks import bench_connor_stevens_mojo, bench_hodgkin_huxley_mojo
from sc_neurocore.neurons.models.connor_stevens import ConnorStevensNeuron
from sc_neurocore.neurons.models.hodgkin_huxley import HodgkinHuxleyNeuron
from tests.benchmark_program import BenchmarkHost, ProgramRun, benchmark_host
from tests.benchmark_program_reports import (
    committed_record,
    expect_measured_lanes,
    expect_source_digests,
    expect_this_host,
)
from tests.studio_linked_installation import REPOSITORY
from tools.benchmark_evidence_gate import committed_source_hash_failures

ALLOWED = "--allow-unavailable-backends"
PROGRAMS: Mapping[str, ModuleType] = {
    "hodgkin_huxley": bench_hodgkin_huxley_mojo,
    "connor_stevens": bench_connor_stevens_mojo,
}
TITLES = {"hodgkin_huxley": "Hodgkin-Huxley", "connor_stevens": "Connor-Stevens"}
ENGINE_SYMBOLS = {"hodgkin_huxley": "HodgkinHuxley", "connor_stevens": "ConnorStevens"}
#: How the Go sources of both models find an event.
CROSSING = "if s.V >= s.VThreshold && vPrev < s.VThreshold {"
STATES = {"hodgkin_huxley": "vmhn", "connor_stevens": "vmhnab"}


@cache
def _model(kernel: str) -> tuple[npt.NDArray[np.float64], int, dict[str, float]]:
    """Return the voltages, the number of events and the last state of the public model."""
    neuron = {"hodgkin_huxley": HodgkinHuxleyNeuron, "connor_stevens": ConnorStevensNeuron}[
        kernel
    ]()
    program = PROGRAMS[kernel]
    trace, events = neuron.simulate(100, program.CURRENT, backend="python")
    return trace, events, {name: float(getattr(neuron, name)) for name in STATES[kernel]}


def _expect_the_model(kernel: str, report: dict[str, Any], lanes: list[str]) -> None:
    """Check the workload, and each lane against the public model."""
    program = PROGRAMS[kernel]
    assert report["schema_version"] == "sc-neurocore.polyglot-benchmark.v1"
    assert report["kernel"] == f"{kernel}_five_runtime"
    workload = report["workload"]
    assert (workload["n_steps"], workload["repeats"]) == (100, 11)
    assert workload["current"] == program.CURRENT
    _, events, state = _model(kernel)
    assert events > 0
    for lane in lanes:
        row, tolerance = report["backends"][lane], program.PARITY_ATOL[lane]
        assert row["event_count"] == events
        assert row["event_count_matches_python"] is row["final_state_matches_python"] is True
        assert row["final_state"] == {
            name: pytest.approx(value, abs=max(tolerance, 1.0e-9)) for name, value in state.items()
        }
        assert 0.0 <= row["parity_max_abs_diff"] <= tolerance
        assert 0.0 <= row["final_state_max_abs_diff"] <= tolerance
    assert report["evidence_class"] == "local_regression_non_isolated"
    assert report["production_speed_claim"] is report["hardware_measurement_claimed"] is False


@pytest.fixture(scope="module", params=PROGRAMS)
def host(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> BenchmarkHost:
    """Lay out a host with every lane that the checkout or its compilers can give."""
    return benchmark_host(tmp_path_factory.mktemp(request.param), request.param)


@pytest.fixture(scope="module")
def measured(host: BenchmarkHost) -> ProgramRun:
    """Measure every lane that this host has, once."""
    return host.measure_what_is_here()


@pytest.fixture(scope="module", params=PROGRAMS)
def bare(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> BenchmarkHost:
    """Lay out a host without the engine and without the Mojo library."""
    root = tmp_path_factory.mktemp(f"{request.param}_bare")
    return benchmark_host(root, request.param, without=("rust", "mojo"))


def _without_commands(folder: Path) -> dict[str, str]:
    """Return the variables of a user who has neither Go nor Julia nor any other tool."""
    folder.mkdir()
    return {"PATH": str(folder), "HOME": str(folder)}


def test_every_lane_of_the_host_computes_the_public_model(
    host: BenchmarkHost, measured: ProgramRun
) -> None:
    """Python gives the numbers of the model, and no other lane leaves its tolerance."""
    assert (measured.returncode, measured.errors) == (0, "")
    order = expect_measured_lanes(measured)
    assert {"python", "rust"} <= set(order)
    report = measured.written()
    _expect_the_model(host.kernel, report, order)
    _, _, state = _model(host.kernel)
    assert report["backends"]["python"]["final_state"] == state


def test_the_program_prints_what_it_wrote(host: BenchmarkHost, measured: ProgramRun) -> None:
    """The text names the lanes in the measured order, each with its difference and its events."""
    report = measured.written()
    order = report["measured_order"]
    lines = measured.output.splitlines()
    assert lines[0] == f"{TITLES[host.kernel]} benchmark: 100 macro steps x 11 repeats"
    for line, lane in zip(lines[1:], order, strict=False):
        row = report["backends"][lane]
        assert line.split(":")[0].strip() == lane
        assert line.endswith(
            f"max|delta|={row['parity_max_abs_diff']:.3e}  events={row['event_count']}"
        )
    assert f"Measured order: {', '.join(order)}" in lines


def test_the_report_binds_its_sources_and_its_host(
    host: BenchmarkHost, measured: ProgramRun
) -> None:
    """The digests are those of the measured files, and the host is the one that the test finds."""
    expect_source_digests(host, measured, PROGRAMS[host.kernel].SOURCE_PATHS)
    expect_this_host(host, measured)


def test_a_program_that_is_not_bound_to_one_processor_refuses(bare: BenchmarkHost) -> None:
    """The refusal names the processors, ends with code 2 and leaves no report."""
    run = bare.run(pinned=False)
    processors = sorted(os.sched_getaffinity(0))
    assert run.output == f"Refusing unpinned benchmark; affinity is {processors}\n"
    assert (run.returncode, run.errors, run.report) == (2, "", None)


def test_a_program_without_its_lanes_refuses_and_names_them(
    bare: BenchmarkHost, tmp_path: Path
) -> None:
    """Nothing is measured until the user allows the absence of the lanes."""
    run = bare.run(environment=_without_commands(tmp_path / "home"))
    assert run.output == "Missing required backend(s): rust, julia, go, mojo\n"
    assert (run.returncode, run.errors, run.report) == (2, "", None)


def test_python_alone_is_measured_and_every_other_lane_has_its_reason(
    bare: BenchmarkHost, tmp_path: Path
) -> None:
    """With the flag the program ends well, and an absent lane has a reason instead of a timing."""
    run = bare.run(ALLOWED, environment=_without_commands(tmp_path / "home"))
    assert (run.returncode, run.errors) == (0, "")
    assert expect_measured_lanes(run) == ["python"]
    report = run.written()
    _expect_the_model(bare.kernel, report, ["python"])
    for lane, reason in {
        "rust": f"Rust engine {ENGINE_SYMBOLS[bare.kernel]} symbol unavailable",
        "julia": f"Julia runtime or {TITLES[bare.kernel]} module unavailable",
        "go": "Go runtime or accelerator module unavailable",
        "mojo": f"compiled lib{bare.kernel}.so unavailable",
    }.items():
        assert report["backends"][lane] == {
            "available": False,
            "used": False,
            "unavailable_reason": reason,
        }
    versions = report["meta"]["runtime_versions"]
    assert {versions[tool] for tool in ("rust", "julia", "go", "mojo")} == {"unavailable"}


@pytest.mark.parametrize(
    ("instead", "code"),
    [("if vPrev < s.VThreshold {", 3), (f"s.V += 1.0e-4\n\t{CROSSING}", 4)],
    ids=["other events", "another voltage"],
)
def test_a_go_lane_that_differs_ends_the_program_with_the_code_of_the_difference(
    bare: BenchmarkHost, instead: str, code: int
) -> None:
    """The report is written, and the exit code says whether events or numbers differ. No go command, no lane."""
    with bare.other_source("go", CROSSING, instead):
        run = bare.run(ALLOWED)
    row = run.written()["backends"]["go"]
    if shutil.which("go") is None:
        assert (run.returncode, row["used"]) == (0, False)
        return
    assert run.returncode == code, run.errors
    assert row["event_count_matches_python"] is (code == 4)
    assert (row["parity_max_abs_diff"] > PROGRAMS[bare.kernel].PARITY_ATOL["go"]) is (code == 4)


@pytest.mark.parametrize("kernel", PROGRAMS)
def test_the_record_in_the_repository_holds_the_model_and_its_sources(kernel: str) -> None:
    """The stored measurement has all five lanes, the result of the model and the sources of its commit."""
    name = f"bench_{kernel}_mojo.json"
    path = REPOSITORY / "benchmarks/results" / name
    assert str(REPOSITORY) not in path.read_text(encoding="utf-8")
    record = committed_record(name)
    assert sorted(record["measured_order"]) == ["go", "julia", "mojo", "python", "rust"]
    _expect_the_model(kernel, record, record["measured_order"])
    assert record["meta"]["single_cpu_pinned"] is True
    assert not committed_source_hash_failures(path, repo_root=REPOSITORY)
