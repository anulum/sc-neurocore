# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — benchmark programs without a safety module on a host that has only Python
"""What the benchmark programs that run no safety module record where they find Python and nothing else."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.benchmark_program import BenchmarkHost, ProgramRun, benchmark_host
from tests.benchmark_program_reports import (
    expect_measured_lanes,
    expect_this_host,
    without_tools,
)

#: What each program says about a lane that is not there.
REASONS = {
    "lapicque": {
        "rust": "Rust engine Lapicque symbol unavailable",
        "julia": "juliacall or Lapicque Julia module unavailable",
        "go": "compiled Go liblapicque.so unavailable",
        "mojo": "compiled Mojo liblapicque.so unavailable",
    },
    "perfect_integrator": {
        "rust": "Rust engine PerfectIntegrator symbol unavailable",
        "julia": "juliacall or Perfect Integrator Julia module unavailable",
        "go": "compiled Go libperfect_integrator.so unavailable",
        "mojo": "compiled Mojo libperfect_integrator.so unavailable",
    },
    "expif": {
        "rust": "Rust engine ExpIF symbol unavailable",
        "julia": "juliacall or ExpIF Julia module unavailable",
        "go": "compiled Go libexpif.so unavailable",
        "mojo": "compiled Mojo libexpif.so unavailable",
    },
    "adex": {
        "rust": "Rust engine AdEx symbol unavailable",
        "julia": "juliacall or AdEx Julia module unavailable",
        "go": "compiled Go libadex.so unavailable",
        "mojo": "compiled Mojo libadex.so unavailable",
    },
    "chialvo_map": {
        "rust": "engine batch function unavailable",
        "julia": "juliacall or Julia module unavailable",
        "go": "libchialvo.so Go build unavailable",
        "mojo": "libchialvo.so Mojo build unavailable",
    },
}
ALLOWED = ("--allow-unpinned", "--allow-unavailable-backends")


@pytest.fixture(scope="module", params=REASONS)
def alone(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> tuple[BenchmarkHost, ProgramRun]:
    """Run a program that is not bound to a processor on a host with Python only."""
    root = tmp_path_factory.mktemp(request.param)
    host = benchmark_host(root, request.param, without=REASONS[request.param])
    return host, host.run(*ALLOWED, pinned=False)


def test_python_alone_is_measured_and_every_other_lane_has_its_reason(
    alone: tuple[BenchmarkHost, ProgramRun],
) -> None:
    """With both flags the program ends well, and an absent lane has a reason instead of a timing."""
    host, run = alone
    assert (run.returncode, run.errors) == (0, "")
    assert expect_measured_lanes(run) == ["python"]
    lanes = run.written()["backends"]
    for lane, reason in REASONS[host.kernel].items():
        assert lanes[lane] == {"available": False, "used": False, "unavailable_reason": reason}


def test_a_program_that_is_not_bound_says_so_in_its_report(
    alone: tuple[BenchmarkHost, ProgramRun],
) -> None:
    """The report names all processors that the program could use."""
    expect_this_host(*alone)


def test_tools_that_are_absent_or_do_not_work_are_recorded(
    alone: tuple[BenchmarkHost, ProgramRun], tmp_path: Path
) -> None:
    """These programs need no compiler, so the absence of the tools changes the versions only."""
    host, _ = alone
    environment, versions = without_tools(tmp_path, ".pixi/bin", "mojo")
    run = host.run(*ALLOWED, environment=environment)
    assert (run.returncode, run.errors) == (0, "")
    recorded = run.written()["meta"]["runtime_versions"]
    assert {name: recorded[name] for name in versions} == versions
