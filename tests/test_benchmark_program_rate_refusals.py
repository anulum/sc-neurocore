# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — measurements that the two rate benchmark programs do not publish
"""The sigmoid and the threshold-linear program write no report about a host, a size or a library that is not right.

Tools that only build the libraries are not needed for a measurement. Their absence is recorded and refuses nothing.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.benchmark_program import BenchmarkHost, ProgramRun, benchmark_host
from tests.benchmark_program_reports import without_tools

SHORT = ("--steps", "8", "--repeats", "1")

#: The programs, each with the name that it gives its parity.
PROGRAMS = {
    "sigmoid_rate": "Sigmoid-rate",
    "threshold_linear_rate": "Threshold-linear",
}


@pytest.fixture(scope="module", params=PROGRAMS)
def bare(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> BenchmarkHost:
    """Lay out a host with one of the programs and without any accelerated lane."""
    root = tmp_path_factory.mktemp(request.param)
    return benchmark_host(root, request.param, without=("rust", "julia", "go", "mojo"))


def _expect_refusal(run: ProgramRun, code: int, sentence: str) -> None:
    """Check the code and the only sentence of a run that wrote no report."""
    assert (run.returncode, run.output, run.errors) == (code, f"{sentence}\n", "")
    assert run.report is None


def test_a_program_that_is_not_bound_to_one_processor_refuses(bare: BenchmarkHost) -> None:
    """The refusal names the flag for an unbound measurement."""
    sentence = "benchmark requires one pinned logical CPU or --allow-unpinned"
    _expect_refusal(bare.run(*SHORT, pinned=False), 2, sentence)


@pytest.mark.parametrize("pinned", [True, False])
def test_a_program_without_its_lanes_refuses_and_names_them(
    bare: BenchmarkHost, pinned: bool
) -> None:
    """With the flag for an unbound program the lanes are still required."""
    run = bare.run(*SHORT, *([] if pinned else ["--allow-unpinned"]), pinned=pinned)
    _expect_refusal(run, 2, "required backends unavailable: rust, julia, go, mojo")


@pytest.mark.parametrize("sizes", [("--steps", "0"), ("--repeats", "-1")], ids=["steps", "repeats"])
def test_a_measurement_without_steps_or_calls_is_not_made(
    bare: BenchmarkHost, sizes: tuple[str, str]
) -> None:
    """The program ends with the message of the rule."""
    run = bare.run(*sizes)
    assert (run.returncode, run.output, run.report) == (1, "", None)
    assert run.errors.endswith("ValueError: steps and repeats must be positive\n")


def test_a_safety_module_that_does_not_compile_stops_the_program(bare: BenchmarkHost) -> None:
    """The safety module is compiled before the measurement, and without it nothing is measured."""
    tests = "mod tests {"
    with bare.other_source("safety", tests, f'{tests}\n    compile_error!("not finished");'):
        run = bare.run("--allow-unavailable-backends", *SHORT)
    _expect_refusal(run, 4, "standalone Rust-safety verification failed")


def test_a_safety_module_whose_test_fails_stops_the_program(bare: BenchmarkHost) -> None:
    """One failed test of the module is enough."""
    tests = "mod tests {"
    failing = f"{tests}\n    #[test]\n    fn unfinished() {{\n        panic!();\n    }}\n"
    with bare.other_source("safety", tests, failing):
        run = bare.run("--allow-unavailable-backends", *SHORT)
    _expect_refusal(run, 4, "standalone Rust-safety verification failed")


def test_a_host_without_the_rust_compiler_stops_the_program(
    bare: BenchmarkHost, tmp_path: Path
) -> None:
    """A safety module that nobody could compile has not passed."""
    run = bare.run("--allow-unavailable-backends", *SHORT, environment={"PATH": str(tmp_path)})
    _expect_refusal(run, 4, "standalone Rust-safety verification failed")


@pytest.mark.parametrize("kernel", PROGRAMS)
def test_a_library_that_differs_is_not_published(tmp_path: Path, kernel: str) -> None:
    """A Go library whose rates are 1e-9 higher ends the program with the parity code and without a report."""
    host = benchmark_host(tmp_path, kernel, without=("julia",))
    host.damage_library("mojo")
    written = "staged := make([]float64, n+1)"
    higher = "for index := range trace {\n\t\ttrace[index] += 1.0e-9\n\t}\n\tfinal.R = trace[n-1]"
    with host.other_source("go", written, f"{higher}\n\t{written}"):
        host.build_library("go")
    run = host.run("--allow-unavailable-backends", *SHORT)
    sentence = f"{PROGRAMS[kernel]} parity failed; benchmark evidence was not written"
    _expect_refusal(run, 3, sentence)


@pytest.mark.parametrize("kernel", PROGRAMS)
def test_tools_that_are_absent_or_do_not_work_are_recorded(tmp_path: Path, kernel: str) -> None:
    """With the Rust tools alone the program measures Python, and it does not search the folders of the installers."""
    host = benchmark_host(tmp_path / "host", kernel, without=("rust", "julia", "go", "mojo"))
    environment, versions = without_tools(tmp_path, ".pixi/bin", "mojo", rust=True)
    run = host.run("--allow-unavailable-backends", *SHORT, environment=environment)
    assert (run.returncode, run.errors) == (0, "")
    report = run.written()
    assert (report["measured_order"], report["binary_hashes"]) == (["python"], {})
    recorded = report["environment"]
    assert recorded["rustc"] == versions["rust"]
    assert {recorded[tool] for tool in ("go", "julia", "mojo")} == {"unavailable"}
