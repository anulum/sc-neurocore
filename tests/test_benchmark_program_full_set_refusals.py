# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Runs of the benchmark programs without their full set of lanes

"""Start the programs that need all five lanes where a lane, the safety module or a result is not as it should be.

The verdict is then negative, and the report still says everything that was measured. It names no binary and no runtime
of a lane that is absent.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.benchmark_program import BenchmarkHost, ProgramRun, benchmark_host
from tests.benchmark_program_full_sets import (
    FULL_SETS,
    LANES,
    SHORT,
    answer,
    expect_full_set,
    rows,
    safety,
)

NATIVE = LANES[1:]
WITHOUT = {"available": False, "used": False, "reason": "runtime unavailable"}

#: A passage of the Go lane of each program with another recurrence.
OTHER = {
    "amari_field": ("(-u[i]+convolution*dx+", "(-u[i]+1.0e-6+convolution*dx+"),
    "brunel_wang": ("candidate := v + dt*k2\n", "candidate := v + dt*k2 + 1.0e-6\n"),
    "compte_wm": (
        "float64(currents[index]), recurrent",
        "float64(currents[index])+1.0e-6, recurrent",
    ),
}


@pytest.fixture(scope="module", params=FULL_SETS)
def bare(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> BenchmarkHost:
    """Lay out a host with one of the programs and without any accelerated lane."""
    return benchmark_host(tmp_path_factory.mktemp(request.param), request.param, without=NATIVE)


def _expect_unfinished(host: BenchmarkHost, run: ProgramRun) -> dict[str, object]:
    """Check the exit code and the verdict of a run without a full set, and return its report."""
    assert run.returncode == FULL_SETS[host.kernel].unfinished
    # Only the program with the code 1 writes a report whatever its verdict is.
    assert (run.report is None) is (run.returncode == 3)
    report = answer(run).written()
    assert report["passed"] is False
    return report


def test_a_host_with_python_alone_gets_a_report(bare: BenchmarkHost) -> None:
    """Python is measured, and the report names nothing of the other lanes."""
    report = _expect_unfinished(bare, bare.run(*SHORT))
    assert expect_full_set(report, FULL_SETS[bare.kernel]) == ["python"]
    assert {lane: rows(report)[lane] for lane in NATIVE} == dict.fromkeys(NATIVE, WITHOUT)
    assert report["binary_hashes"] == {}
    environment = report["environment"]
    assert isinstance(environment, dict)
    assert environment["julia_runtime"] == environment["go_binary"] == "unavailable"
    assert safety(report)["passed"] is True


@pytest.mark.parametrize(
    "unfinished",
    [
        '    compile_error!("not finished");\n',
        "    #[test]\n    fn unfinished() {\n        panic!();\n    }\n",
    ],
    ids=["not compiled", "a failed test"],
)
def test_a_report_says_that_the_safety_module_failed(bare: BenchmarkHost, unfinished: str) -> None:
    """The end of the compiler's or of the test's output stands beside the exit code."""
    tests = "mod tests {\n"
    with bare.other_source("safety", tests, tests + unfinished):
        report = _expect_unfinished(bare, bare.run(*SHORT))
    found = safety(report)
    assert found["passed"] is False
    assert found["returncode"] != 0
    assert "unfinished" in "".join(found["output_tail"]).replace("not finished", "unfinished")


@pytest.mark.parametrize("option", ["--steps", "--repeats"])
def test_a_program_refuses_a_request_without_a_measurement(
    bare: BenchmarkHost, option: str
) -> None:
    """Zero steps or repetitions give no median, and the refusal says what is wrong."""
    run = bare.run(option, "0")
    assert (run.returncode, run.output, run.report) == (2, "", None)
    assert run.errors.endswith(": error: steps and repeats must be positive\n")


def test_a_program_that_is_not_bound_to_one_processor_says_so(bare: BenchmarkHost) -> None:
    """Two programs refuse to measure, the third records that it was not bound."""
    run = bare.run(*SHORT, pinned=False)
    if run.returncode == 2:
        assert run.output == "benchmark requires taskset pinning to one logical CPU\n"
        assert (run.errors, run.report) == ("", None)
    else:
        assert bare.kernel == "compte_wm"
        assert _expect_unfinished(bare, run)["meta"] == {
            "single_cpu_pinned": False,
            "exclusive_cpu_isolation_claimed": False,
        }


@pytest.mark.parametrize("kernel", FULL_SETS)
def test_a_library_that_differs_has_no_parity(tmp_path: Path, kernel: str) -> None:
    """A Go lane with another recurrence is measured, and its row says how far it lies from Python."""
    host = benchmark_host(tmp_path, kernel, without=NATIVE)
    with host.other_source("go", *OTHER[kernel]):
        host.build_library("go")
    report = _expect_unfinished(host, host.run(*SHORT))
    row = rows(report)["go"]
    assert row["used"] is True
    assert row["trace_matches_python"] is False
    gaps = [value for name, value in row.items() if name.endswith("max_abs_diff")]
    assert max(gaps) > row["parity_tolerance"]
    binaries = report["binary_hashes"]
    assert isinstance(binaries, dict)
    assert set(binaries) == {"go_shared_library"}
