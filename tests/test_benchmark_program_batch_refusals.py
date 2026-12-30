# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Refusals of the benchmark programs of the batch models

"""Start the benchmark programs of the batch models where a lane, a tool or a result is not as it should be.

A host may lack a lane, and a user may allow it. The report then says so, and it names no binary and no runtime of the
absent lane. A safety module that fails and a lane that computes something else end a program without a report.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.benchmark_program import BenchmarkHost, ProgramRun, benchmark_host
from tests.benchmark_program_batches import SHORT
from tests.benchmark_program_rate_reports import expect_rate_order
from tests.benchmark_program_reports import without_tools

NATIVE = ("rust", "julia", "go", "mojo")
PARITY = "runtime parity exceeded the declared tolerance"

#: The sentence of each program about a lane that differs, and a passage of its Go lane with another recurrence.
PROGRAMS = {
    "alpha": (PARITY, "v = vNext\n", "v = vNext + 1.0e-6\n"),
    "resonate_and_fire": (PARITY, "x, y = nextX, nextY", "x, y = nextX+1.0e-6, nextY"),
    "adaptive_threshold_if": (
        PARITY,
        "v, theta = nextV, nextTheta",
        "v, theta = nextV+1.0e-6, nextTheta",
    ),
    "wong_wang": (
        "Wong-Wang parity failed; benchmark evidence was not written",
        "s1, s2, noise1, noise2 = nextS1,",
        "s1, s2, noise1, noise2 = nextS1+1.0e-6,",
    ),
    "wilson_cowan": (
        "Wilson-Cowan parity failed; benchmark evidence was not written",
        "\t\te = nextE\n",
        "\t\te = nextE + 1.0e-6\n",
    ),
    "jansen_rit": (PARITY, "y5f = next[0],", "y5f = next[0]+1.0e-6,"),
    "ermentrout_kopell_pop": (PARITY, "r, v = nextR, nextV", "r, v = nextR+1.0e-6, nextV"),
}


@pytest.fixture(scope="module", params=PROGRAMS)
def bare(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> BenchmarkHost:
    """Lay out a host with one of the programs and without any accelerated lane."""
    return benchmark_host(tmp_path_factory.mktemp(request.param), request.param, without=NATIVE)


def _expect_refusal(run: ProgramRun, code: int, sentence: str) -> None:
    """Check the code and the only sentence of a run that wrote no report."""
    assert (run.returncode, run.output, run.errors) == (code, f"{sentence}\n", "")
    assert run.report is None


def test_a_program_that_is_not_bound_to_one_processor_refuses(bare: BenchmarkHost) -> None:
    """The refusal names the flag for an unbound measurement."""
    sentence = "benchmark requires one pinned logical CPU or --allow-unpinned"
    _expect_refusal(bare.run(*SHORT, pinned=False), 2, sentence)


def test_a_program_without_its_lanes_refuses_and_names_them(bare: BenchmarkHost) -> None:
    """Nothing is measured until the user allows the absence of the lanes."""
    _expect_refusal(bare.run(*SHORT), 2, "required backends unavailable: rust, julia, go, mojo")


def test_a_host_with_python_alone_gets_a_complete_report(bare: BenchmarkHost) -> None:
    """With the flag Python is measured, and the report names nothing of a lane that was not."""
    run = bare.run("--allow-unavailable-backends", *SHORT)
    assert (run.returncode, run.errors) == (0, "")
    report = run.written()
    assert expect_rate_order(report, repeats=2) == ["python"]
    assert report["binary_hashes"] == {}
    environment = report["environment"]
    assert (environment["julia_runtime"], environment["go_binary"]) == ("unavailable",) * 2
    for lane in NATIVE:
        assert report["backends"][lane] == {
            "available": False,
            "used": False,
            "unavailable_reason": f"{lane} runtime or artefact unavailable",
        }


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
    """A Go lane with another recurrence ends the program with the parity code and without a report."""
    sentence, written, instead = PROGRAMS[kernel]
    host = benchmark_host(tmp_path, kernel, without=NATIVE)
    with host.other_source("go", written, instead):
        host.build_library("go")
    _expect_refusal(host.run("--allow-unavailable-backends", *SHORT), 3, sentence)


def test_a_library_is_named_where_the_go_command_is_gone(tmp_path: Path) -> None:
    """A user may run a library that another host has built. Only what the Go command says about it is absent."""
    host = benchmark_host(tmp_path / "host", "alpha", without=NATIVE)
    host.build_library("go")
    environment, versions = without_tools(tmp_path, ".pixi/bin", "mojo", rust=True)
    run = host.run("--allow-unavailable-backends", *SHORT, environment=environment)
    assert (run.returncode, run.errors) == (0, "")
    report = run.written()
    assert expect_rate_order(report, repeats=2) == ["python", "go"]
    assert set(report["binary_hashes"]) == {"go_shared_library"}
    recorded = report["environment"]
    assert recorded["rustc"] == versions["rust"]
    assert {recorded[name] for name in ("go_binary", "go_cli", "julia_cli", "mojo_cli")} == {
        "unavailable"
    }
