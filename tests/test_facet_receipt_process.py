# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Native recorder subprocess lifetime contracts

"""Exercise actual recorder subprocess cleanup on the current operating system."""

from __future__ import annotations

import _thread
import ctypes
import json
import math
import os
import sys
import threading
import time
import venv
from pathlib import Path

import pytest

from tests.facet_receipt_budget_support import (
    BUDGET_FACTOR,
    command_budget,
    poll_interval,
    usable_processors,
)
from tests.interrupt_support import python_interrupts
from tools.facet_receipt import run_command


def _require_process_exit(pid: int, *, wait_ms: int) -> None:
    """Require the recorded process to have exited.

    Parameters
    ----------
    pid : int
        Process identifier reported by the running interpreter.
    wait_ms : int
        Zero for the recorder's own child. Only the Windows launcher's
        interpreter can take time to exit after the launcher has stopped.
    """
    if sys.platform == "win32":
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = (ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32)
        kernel.OpenProcess.restype = ctypes.c_void_p
        kernel.WaitForSingleObject.argtypes = (ctypes.c_void_p, ctypes.c_uint32)
        kernel.WaitForSingleObject.restype = ctypes.c_uint32
        kernel.CloseHandle.argtypes = (ctypes.c_void_p,)
        kernel.CloseHandle.restype = ctypes.c_int
        handle = kernel.OpenProcess(0x00100000, False, pid)
        if handle:
            try:
                assert kernel.WaitForSingleObject(handle, wait_ms) == 0
            finally:
                assert kernel.CloseHandle(handle)
        else:
            assert ctypes.get_last_error() == 87
    else:
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


@pytest.mark.parametrize(
    "runtime",
    ["current", "venv"]
    if sys.platform == "win32" and sys.prefix == sys.base_prefix
    else ["current"],
)
@pytest.mark.parametrize("termination", ["interruption", "timeout"])
def test_native_recorder_reaps_the_started_child(
    tmp_path: Path, termination: str, runtime: str
) -> None:
    """Check shutdown after an interrupt or timeout, including the Windows launcher.

    Parameters
    ----------
    tmp_path : Path
        Private directory for the process records and the optional environment.
    termination : str
        Interrupt the recorder after startup or let the command time out.
    runtime : str
        Use the current Python. A direct Windows run also tests a new virtual
        environment so that the launcher path runs on a hosted machine.
    """
    executable = sys.executable
    if runtime == "venv":
        environment = tmp_path / "venv"
        venv.create(environment, with_pip=False)
        executable = str(environment / "Scripts" / "python.exe")

    started = time.monotonic()
    baseline_status, baseline_counts, baseline_outcome, _ = run_command(
        [executable, "-c", "pass"], timeout=None
    )
    baseline = time.monotonic() - started
    assert baseline_status == 0
    assert baseline_counts["passed"] == 0
    assert baseline_outcome == "skipped"
    budget = command_budget(baseline)
    interval = poll_interval(baseline)
    pid_file = tmp_path / "child.pid"
    completed = tmp_path / "child.completed"
    program = """
import os
import sys
import time
from pathlib import Path

record = Path(sys.argv[1])
pending = record.with_suffix(".tmp")
pending.write_text(f"{os.getpid()} {os.getppid()}")
pending.replace(record)
print("started", flush=True)
time.sleep(float(sys.argv[3]))
Path(sys.argv[2]).write_text("completed")
"""
    command = [executable, "-c", program, str(pid_file), str(completed), str(2 * budget)]
    stopped = threading.Event()
    observed = threading.Event()
    deadline = time.monotonic() + budget

    def interrupt_started_child() -> None:
        """Signal the actual calling thread only after its subprocess reports startup."""
        while not stopped.wait(interval) and time.monotonic() < deadline:
            if pid_file.is_file():
                observed.set()
                _thread.interrupt_main()
                return

    control = threading.Thread(target=interrupt_started_child)
    try:
        if termination == "interruption":
            with python_interrupts(), pytest.raises(KeyboardInterrupt):
                control.start()
                run_command(command, timeout=budget)
        else:
            status, counts, outcome, tool = run_command(command, timeout=budget)
            assert status == -1
            assert outcome == "timeout"
            assert all(value == 0 for value in counts.values())
            assert "started" in tool["stdout"]
    finally:
        stopped.set()
        if control.ident is not None:
            control.join(timeout=budget)
            assert not control.is_alive()
    assert termination == "timeout" or observed.is_set()
    pid, parent_pid = map(int, pid_file.read_text().split())
    launcher_pid = parent_pid if parent_pid != os.getpid() else None
    if runtime == "venv":
        assert launcher_pid is not None
    child_wait_ms = 0
    if launcher_pid is not None:
        assert sys.platform == "win32"
        _require_process_exit(launcher_pid, wait_ms=0)
        # Windows can signal the interpreter after the launcher's job closes.
        child_wait_ms = math.ceil(budget * 1000)
    _require_process_exit(pid, wait_ms=child_wait_ms)
    assert not completed.exists()
    (tmp_path / "native-process-control.json").write_text(
        json.dumps(
            {
                "platform": sys.platform,
                "termination": termination,
                "child_pid": pid,
                "launcher_pid": launcher_pid,
                "child_wait_ms": child_wait_ms,
                "command": command,
                "measured_baseline_seconds": baseline,
                "usable_processors": usable_processors(),
                "budget_factor": BUDGET_FACTOR,
                "budget_seconds": budget,
                "poll_interval_seconds": interval,
                "native_process_exit_verified": True,
                "scientific_receipt_credit": False,
            },
            indent=2,
        )
        + "\n"
    )
