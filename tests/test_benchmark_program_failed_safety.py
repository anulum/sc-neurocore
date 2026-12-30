# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — benchmark programs on a host whose Rust safety module or tools do not work
"""A benchmark program whose Rust safety module fails writes its whole report and ends with a code of its own.

The runs of this module also have no accelerated lane and no bound processor, which the user allows. So their reports
show at the same time how a program records what it could not use.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.benchmark_program import BenchmarkHost, ProgramRun, benchmark_host
from tests.benchmark_program_reports import (
    expect_measured_lanes,
    expect_this_host,
    without_tools,
)

ALLOWED = ("--allow-unpinned", "--allow-unavailable-backends")

#: What each program says about a lane that is not there.
REASONS = {
    "mcculloch_pitts": {
        "rust": "Rust McCulloch-Pitts batch unavailable",
        "julia": "juliacall or Julia module unavailable",
        "go": "compiled Go library unavailable",
        "mojo": "compiled Mojo library unavailable",
    },
    "poisson": {
        "rust": "Rust engine batch unavailable",
        "julia": "juliacall or Poisson module unavailable",
        "go": "compiled Go libpoisson.so unavailable",
        "mojo": "compiled Mojo libpoisson.so unavailable",
    },
    "theta": {
        "rust": "Rust engine Theta symbol unavailable",
        "julia": "juliacall or Theta module unavailable",
        "go": "compiled Go libtheta.so unavailable",
        "mojo": "compiled Mojo libtheta.so unavailable",
    },
    "quadratic_if": {
        "rust": "Rust engine QuadraticIF symbol unavailable",
        "julia": "juliacall or Quadratic IF module unavailable",
        "go": "compiled Go libquadratic_if.so unavailable",
        "mojo": "compiled Mojo libquadratic_if.so unavailable",
    },
    "dpi_neuron": {
        "rust": "Rust engine DPI symbol unavailable",
        "julia": "juliacall or DPI module unavailable",
        "go": "compiled Go libdpi_neuron.so unavailable",
        "mojo": "compiled Mojo libdpi_neuron.so unavailable",
    },
    "coba_lif": {
        "rust": "Rust engine batch unavailable",
        "julia": "juliacall or COBA LIF module unavailable",
        "go": "compiled Go libcoba_lif.so unavailable",
        "mojo": "compiled Mojo libcoba_lif.so unavailable",
    },
    "escape_rate": {
        "rust": "Rust engine batch unavailable",
        "julia": "juliacall or EscapeRate module unavailable",
        "go": "compiled Go libescape_rate.so unavailable",
        "mojo": "compiled Mojo libescape_rate.so unavailable",
    },
    "iqif": {
        "rust": "Rust engine IQIF batch unavailable",
        "julia": "juliacall or IQIF module unavailable",
        "go": "compiled Go libiqif.so unavailable",
        "mojo": "compiled Mojo libiqif.so unavailable",
    },
}

#: A changed rule for which the tests of a safety module that is compiled on its own fail.
OTHER_RULES = {
    "mcculloch_pitts": ("excitatory_count >= self.theta", "excitatory_count > self.theta"),
    "poisson": ("let hazard = rate_hz * self.dt_ms / 1000.0;", "let hazard = rate_hz / 1.0e4;"),
    "coba_lif": (
        "self.refractory_time <= self.dt * (1.0 + 1.0e-12)",
        "self.refractory_time <= 0.0",
    ),
    "escape_rate": ("(-self.dt / self.tau_m).exp()", "1.0 - self.dt / self.tau_m"),
    "iqif": ("candidate > self.v_max", "candidate >= self.v_max - 60"),
}


def _host(root: Path, kernel: str) -> BenchmarkHost:
    """Lay out a host on which a program finds Python only."""
    return benchmark_host(root, kernel, without=REASONS[kernel])


@pytest.fixture(scope="module", params=REASONS)
def broken(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> tuple[BenchmarkHost, ProgramRun]:
    """Run a program on a host whose safety module does not compile."""
    host = _host(tmp_path_factory.mktemp(request.param), request.param)
    tests = "mod tests {"
    broken_tests = f'{tests}\n    compile_error!("this module does not compile");'
    with host.other_source("safety", tests, broken_tests):
        return host, host.run(*ALLOWED, pinned=False)


def test_a_safety_module_that_does_not_compile_ends_the_program_with_its_code(
    broken: tuple[BenchmarkHost, ProgramRun],
) -> None:
    """The report holds the message of the compiler, although the measurement itself is right."""
    _, run = broken
    assert (run.returncode, run.errors) == (5, "")
    safety = run.written()["verification"]["rust_safety"]
    assert safety["passed"] is False
    assert safety["returncode"] in (1, 101)
    assert any(
        line.startswith("error: could not compile") or "aborting due to" in line
        for line in safety["output_tail"]
    )


def test_absent_lanes_stand_in_the_report_with_their_reasons(
    broken: tuple[BenchmarkHost, ProgramRun],
) -> None:
    """An absent lane has no timing, and only the lanes that ran are put in order."""
    host, run = broken
    reasons = REASONS[host.kernel]
    lanes = run.written()["backends"]
    for lane, reason in reasons.items():
        assert lanes[lane] == {"available": False, "used": False, "unavailable_reason": reason}
    assert set(expect_measured_lanes(run)) == set(lanes) - set(reasons)


def test_a_program_that_is_not_bound_says_so_in_its_report(
    broken: tuple[BenchmarkHost, ProgramRun],
) -> None:
    """The report names all processors that the program could use."""
    host, run = broken
    expect_this_host(host, run)


@pytest.mark.parametrize("kernel", OTHER_RULES)
def test_a_safety_module_whose_tests_fail_ends_the_program_with_its_code(
    tmp_path: Path, kernel: str
) -> None:
    """The report holds the result of the tests that did not pass."""
    host = _host(tmp_path, kernel)
    with host.other_source("safety", *OTHER_RULES[kernel]):
        run = host.run(*ALLOWED)
    assert run.returncode == 5
    safety = run.written()["verification"]["rust_safety"]
    assert (safety["passed"], safety["returncode"]) == (False, 101)
    assert safety["output_tail"][-1].startswith("test result: FAILED.")


@pytest.mark.parametrize(
    ("kernel", "place", "tool", "command"),
    [
        ("mcculloch_pitts", ".juliaup/bin", "julia", "rustc"),
        ("poisson", ".pixi/bin", "mojo", "rustc"),
        ("theta", ".pixi/bin", "mojo", "cargo"),
        ("quadratic_if", ".pixi/bin", "mojo", "cargo"),
        ("dpi_neuron", ".pixi/bin", "mojo", "cargo"),
        ("coba_lif", ".pixi/bin", "mojo", "rustc"),
        ("escape_rate", ".pixi/bin", "mojo", "rustc"),
        ("iqif", ".juliaup/bin", "julia", "rustc"),
    ],
)
def test_tools_that_are_absent_or_do_not_work_are_recorded(
    tmp_path: Path, kernel: str, place: str, tool: str, command: str
) -> None:
    """Without the Rust tools the safety module has not passed, and a tool that does not start has no version."""
    host = _host(tmp_path / "host", kernel)
    environment, versions = without_tools(tmp_path, place, tool)
    run = host.run(*ALLOWED, environment=environment)
    assert run.returncode == 5
    report = run.written()
    safety = report["verification"]["rust_safety"]
    assert (safety["passed"], safety["returncode"]) == (False, -1)
    assert command in safety["output_tail"][0]
    recorded = report["meta"]["runtime_versions"]
    assert {name: recorded[name] for name in versions} == versions


@pytest.mark.parametrize(
    ("kernel", "place", "tool"),
    [
        ("mcculloch_pitts", ".juliaup/bin", "julia"),
        ("theta", ".pixi/bin", "mojo"),
        ("quadratic_if", ".pixi/bin", "mojo"),
        ("dpi_neuron", ".pixi/bin", "mojo"),
    ],
)
def test_a_host_with_the_rust_tools_alone_passes_the_safety_module(
    tmp_path: Path, kernel: str, place: str, tool: str
) -> None:
    """The safety module needs Rust only, and the report names the tools that are absent or do not work."""
    host = _host(tmp_path / "host", kernel)
    environment, versions = without_tools(tmp_path, place, tool, rust=True)
    run = host.run(*ALLOWED, environment=environment)
    assert (run.returncode, run.errors) == (0, "")
    report = run.written()
    assert report["verification"]["rust_safety"]["passed"] is True
    recorded = report["meta"]["runtime_versions"]
    assert {name: recorded[name] for name in versions} == versions
