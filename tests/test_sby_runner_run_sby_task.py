# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — runs of one SymbiYosys job by the shared runner

"""The shared runner starts the installed SymbiYosys, reads its verdict and ends it on time."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from sc_neurocore.compiler._sby_runner import run_sby_task
from tests.formal_proof_tools import needs_proofs
from tools.host_limits import time_limit


def _write_counter(folder: Path, bound: int, mode: str = "bmc") -> None:
    """Ask whether a free-running counter of four bits stays below a bound for eight steps."""
    (folder / "count.v").write_text(
        "module count(input wire clk);\n"
        "  reg [3:0] c = 0;\n"
        "  always @(posedge clk) begin c <= c + 1; below: assert (c < "
        f"{bound}); end\n"
        "endmodule\n",
        encoding="utf-8",
    )
    (folder / "count.sby").write_text(
        f"[options]\nmode {mode}\ndepth 8\n[engines]\nsmtbmc yices\n"
        "[script]\nread_verilog -sv -formal count.v\nprep -top count\n[files]\ncount.v\n",
        encoding="utf-8",
    )


@needs_proofs
def test_a_proven_job_has_no_counterexample(tmp_path: Path) -> None:
    """The counter does not reach 12 in eight steps."""
    _write_counter(tmp_path, 12)
    run = run_sby_task(tmp_path, "count.sby", timeout_s=time_limit(60))
    assert (run.verdict, run.rc, run.returncode) == ("PASS", 0, 0)
    assert (run.counterexample, run.trace_path) == (None, None)
    assert any("returned pass" in line for line in run.summary)
    assert "DONE (PASS, rc=0)" in run.stdout


@needs_proofs
@pytest.mark.parametrize("mode", ["bmc", "prove"])
def test_a_refuted_job_names_the_assertion_and_its_trace(mode: str, tmp_path: Path) -> None:
    """An induction adds the name of its half to the line that names the trace."""
    _write_counter(tmp_path, 5, mode)
    run = run_sby_task(tmp_path, "count.sby", timeout_s=time_limit(60))
    assert (run.verdict, run.rc, run.returncode) == ("FAIL", 2, 2)
    assert run.counterexample is not None
    assert run.counterexample.startswith("failed assertion count.below at count.v:3")
    assert run.trace_path is not None
    assert "$enddefinitions" in Path(run.trace_path).read_text(encoding="utf-8")


def _write_factoring(folder: Path) -> None:
    """Ask whether a 64-bit product of two primes has no factors, which keeps a solver busy for hours."""
    (folder / "factor.v").write_text(
        "module factor(input wire [31:0] a, input wire [31:0] b);\n"
        "  wire [63:0] product = {32'b0, a} * {32'b0, b};\n"
        f"  always @* prime: assert (a == 1 || b == 1 || product != 64'd{3037000493 * 2654435761});\n"
        "endmodule\n",
        encoding="utf-8",
    )
    (folder / "factor.sby").write_text(
        "[options]\nmode bmc\ndepth 1\n[engines]\nsmtbmc yices\n"
        "[script]\nread_verilog -sv -formal factor.v\nprep -top factor\n[files]\nfactor.v\n",
        encoding="utf-8",
    )


def _solvers(folder: Path) -> set[int]:
    """Return the running Yices processes that work below a folder."""
    found = set()
    for process in Path("/proc").glob("[0-9]*"):
        try:
            name = (process / "comm").read_text(encoding="utf-8").strip()
            if name == "yices-smt2" and (process / "cwd").resolve(True).is_relative_to(folder):
                found.add(int(process.name))
        except OSError:
            continue  # the process has ended, or belongs to somebody else
    return found


def _has_ended(pid: int) -> bool:
    """Wait for the end of a process that is no child of this one."""
    deadline = time.monotonic() + time_limit(60.0)
    while time.monotonic() < deadline:
        try:
            state = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8").rpartition(")")[2]
        except FileNotFoundError:
            return True
        if state.split()[0] == "Z":
            return True
        time.sleep(0.05)
    return False


@needs_proofs
def test_a_job_that_exceeds_its_limit_takes_its_solver_along(tmp_path: Path) -> None:
    """SymbiYosys ends the process groups of its solvers when it is asked to stop."""
    _write_factoring(tmp_path)
    started: set[int] = set()
    seconds = 4.0  # expires: the solver needs hours
    while not started and seconds <= time_limit(120.0):
        with ThreadPoolExecutor(1) as pool:
            job = pool.submit(run_sby_task, tmp_path, "factor.sby", timeout_s=seconds)
            while not job.done():
                started |= _solvers(tmp_path)
                time.sleep(0.05)
        with pytest.raises(
            RuntimeError, match=f"^sby task 'factor.sby' timed out after {seconds}s"
        ):
            job.result()
        seconds *= 2
    assert started, "SymbiYosys did not come to its solver"
    assert all(_has_ended(pid) for pid in started)


# Audit hooks cannot be unregistered. Isolate both the observer and the signal
# mask in one interpreter. The FIFO keeps the real sby from completing.
# Signal at launch. Waiting one second races the start of the interpreter
# and can measure the time it takes to write coverage data on exit instead.
# The solver test above checks shutdown after the proof has started.
_OBSERVE_SIGNALS = """
import json
import signal
import subprocess
import sys
from pathlib import Path

from sc_neurocore.compiler._sby_runner import run_sby_task

signals = []
def observe(event, args):
    if event == "os.kill":
        signals.append(args)

signal.signal(signal.SIGTERM, signal.SIG_DFL)
mask = signal.SIG_BLOCK if sys.argv[2] == "blocked" else signal.SIG_UNBLOCK
signal.pthread_sigmask(mask, {signal.SIGTERM})
sys.addaudithook(observe)
try:
    run_sby_task(Path(sys.argv[1]), "waiting.sby", timeout_s=0.0)  # expires: no time left at launch
except RuntimeError as error:
    if not isinstance(error.__cause__, subprocess.TimeoutExpired) or error.__cause__.timeout != 0:
        raise
    print(json.dumps(signals))
"""


@pytest.mark.parametrize("stalls_on_shutdown", [False, True])
def test_a_program_that_ignores_the_request_to_stop_is_killed(
    tmp_path: Path, stalls_on_shutdown: bool
) -> None:
    """An expired launch needs SIGKILL only when SymbiYosys inherits a blocked SIGTERM."""
    os.mkfifo(tmp_path / "waiting.sby")
    mode = "blocked" if stalls_on_shutdown else "normal"
    observed = subprocess.run(
        [sys.executable, "-c", _OBSERVE_SIGNALS, str(tmp_path), mode],
        check=True,
        capture_output=True,
        text=True,
        timeout=time_limit(60),
    )
    signals = json.loads(observed.stdout)
    pid = signals[0][0]
    assert pid > 0
    expected = [[pid, signal.SIGTERM]]
    if stalls_on_shutdown:
        expected.append([pid, signal.SIGKILL])
    assert signals == expected
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_a_program_without_a_verdict_leaves_its_reason(tmp_path: Path) -> None:
    """A missing task gives an actual diagnostic on stderr and no proof verdict."""
    run = run_sby_task(tmp_path, "absent.sby", timeout_s=time_limit(60))
    assert (run.verdict, run.rc, run.returncode) == ("UNKNOWN", -1, 1)
    assert run.stdout == ""
    assert "absent.sby" in run.stderr
    assert run.summary == []
