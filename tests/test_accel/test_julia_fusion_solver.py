# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Julia fusion solver wrapper tests

"""Run the Julia fusion-solver wrapper with a real Julia.

DifferentialEquations.jl is no dependency of the test environment. The runs that reach their end therefore time cases
of their own through the timing file of the solvers; the run of the solver script itself ends at the missing package.
"""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path

import pytest

from sc_neurocore.accel.julia import solvers
from sc_neurocore.accel.julia.solvers import JuliaFusionSolver
from tests.julia_requirement import require_julia_executable
from tools.host_limits import time_limit

_TIMING = Path(solvers.__file__).with_name("solver_timing.jl")
_COUNTED_CASES = f"""
include(raw"{_TIMING}")
const calls = Dict("first" => 0, "second" => 0)
cases = [(name, () -> calls[name] += 1) for name in ("first", "second")]
time_cases(stdout, cases, solve_count(ARGS))
println("calls ", calls["first"], " ", calls["second"])
"""


@pytest.fixture
def only_the_standard_library(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hide the packages that the user of this host has installed for Julia."""
    monkeypatch.setenv("JULIA_LOAD_PATH", "@stdlib")


def _records(caplog: pytest.LogCaptureFixture) -> list[tuple[int, str]]:
    """Return the wrapper's captured log levels and messages."""
    return [
        (record.levelno, record.getMessage())
        for record in caplog.records
        if record.name == solvers.__name__
    ]


@pytest.mark.usefixtures("only_the_standard_library")
def test_every_case_is_solved_as_often_as_the_caller_asks(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, capfd: pytest.CaptureFixture[str]
) -> None:
    """One solve compiles a case and ``steps`` solves are timed; the run is logged."""
    solver = JuliaFusionSolver(julia_bin=require_julia_executable())
    solver.julia_script = tmp_path / "counted_cases.jl"
    solver.julia_script.write_text(_COUNTED_CASES, encoding="utf-8")
    with caplog.at_level(logging.INFO, logger=solvers.__name__):
        solver.run_dynamics(7)
    first, second, calls = capfd.readouterr().out.splitlines()
    assert first.split()[0] == "first" and second.split()[0] == "second"
    assert first.endswith(" ms/solve") and float(first.split()[1]) >= 0.0
    assert calls == "calls 8 8"
    assert _records(caplog) == [(logging.INFO, "Running counted_cases.jl with 7 solves per case")]


@pytest.mark.usefixtures("only_the_standard_library")
def test_a_failed_run_of_the_solver_script_is_logged_and_raised(
    caplog: pytest.LogCaptureFixture, capfd: pytest.CaptureFixture[str]
) -> None:
    """Without its package the script ends with an error, which names the Julia of ``PATH`` and the count."""
    julia = require_julia_executable()
    solver = JuliaFusionSolver()
    with (
        caplog.at_level(logging.INFO, logger=solvers.__name__),
        pytest.raises(subprocess.CalledProcessError) as failure,
    ):
        solver.run_dynamics(3)
    assert failure.value.returncode == 1
    assert failure.value.cmd == [
        julia,
        str(Path(solvers.__file__).with_name("fusion_solver.jl")),
        "3",
    ]
    assert "Package DifferentialEquations not found" in capfd.readouterr().err
    (_, (level, message)) = _records(caplog)
    assert level == logging.ERROR and message.startswith("Julia fusion solver failed: ")


@pytest.mark.parametrize("steps", [0, -4])
def test_a_run_without_a_timed_solve_is_refused_before_julia_starts(steps: int) -> None:
    """The mean of no solve does not exist."""
    solver = JuliaFusionSolver(julia_bin="julia-is-not-started")
    with pytest.raises(ValueError, match=f"^steps must be at least 1, got {steps}$"):
        solver.run_dynamics(steps)


@pytest.mark.usefixtures("only_the_standard_library")
@pytest.mark.parametrize(
    ("arguments", "count"),
    [([], "100"), (["1"], "1"), (["250"], "250")],
)
def test_the_script_reads_its_only_argument(arguments: list[str], count: str) -> None:
    """Started by hand without an argument, the script times 100 solves of each case."""
    run = _solve_count(arguments)
    assert (run.returncode, run.stdout) == (0, count)


@pytest.mark.usefixtures("only_the_standard_library")
@pytest.mark.parametrize("arguments", [["0"], ["-3"], ["ten"], ["5", "6"]])
def test_the_script_refuses_what_is_no_count(arguments: list[str]) -> None:
    """The refusal repeats the arguments."""
    run = _solve_count(arguments)
    assert run.returncode == 1
    assert f"expected one positive number of solves, got {' '.join(arguments)}" in run.stderr


def _solve_count(arguments: list[str]) -> subprocess.CompletedProcess[str]:
    """Print in Julia what the timing file reads from ``arguments``."""
    program = f'include(raw"{_TIMING}"); print(solve_count(ARGS))'
    command = [require_julia_executable(), "--startup-file=no", "-e", program, "--", *arguments]
    return subprocess.run(command, capture_output=True, encoding="utf-8", timeout=time_limit(120))


def test_without_julia_on_path_construction_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no executable given and none on ``PATH``, construction is refused."""
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="Julia binary not found"):
        JuliaFusionSolver()
