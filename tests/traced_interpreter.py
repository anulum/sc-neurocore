# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Real programs whose kernel refuses or waits at a chosen moment

"""Run a Python program whose kernel refuses one call, or that waits right after one.

Some refusals need a kernel that fails at one exact moment, and some need a file
that changes between two calls of the program. ``strace`` provides both for a
real child process: it lets the kernel answer a chosen call on a chosen path with
an error, or stops the process there. A stopped program waits until the test has
changed the files and lets it go on, so no case depends on the time anything
takes.
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from tools.host_limits import time_limit

#: The reason a host without the tracer skips these cases.
NO_TRACER = "strace is not installed"
TRACER = shutil.which("strace")


@dataclass(frozen=True, slots=True)
class TracedRun:
    """What a traced program left.

    Attributes
    ----------
    stdout : str
        The program's standard output.
    trace : str
        The traced calls, one in each line.
    """

    stdout: str
    trace: str


def _start(
    folder: Path, program: str, arguments: tuple[str, ...], *, calls: str, path: str, inject: str
) -> tuple[subprocess.Popen[str], Path]:
    """Start the program under the tracer and return it with the trace file."""
    assert TRACER is not None, NO_TRACER
    script, trace = folder / "traced_program.py", folder / "traced_calls.txt"
    script.write_text(program, encoding="utf-8")
    watched = ["-P", path] if path else []
    process = subprocess.Popen(
        [TRACER, "-qq", "-y", *watched, "-e", f"trace={calls}", "-e", f"inject={calls}:{inject}"]
        + ["-o", str(trace), sys.executable, "-B", str(script), *arguments],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return process, trace


def _finish(process: subprocess.Popen[str], trace: Path) -> TracedRun:
    """Wait for the program and return what it left; a failed program fails the test."""
    try:
        stdout, stderr = process.communicate(timeout=time_limit(120))
    finally:
        process.kill()
    assert process.returncode == 0, stdout + stderr
    return TracedRun(stdout, trace.read_text(encoding="utf-8", errors="replace"))


def run_with_a_refused_call(
    folder: Path, program: str, *arguments: str, calls: str, path: str, error: str
) -> TracedRun:
    """Run a program for which the kernel refuses every named call on one path.

    Parameters
    ----------
    folder : Path
        Folder for the program and the trace.
    program : str
        Python source of the program.
    *arguments : str
        Arguments of the program.
    calls : str
        System calls to refuse, separated by commas.
    path : str
        The path as the program names it.
    error : str
        Name of the error the kernel returns, for example ``"EIO"``.

    Returns
    -------
    TracedRun
        The output, and the trace that shows the refused call.
    """
    process, trace = _start(
        folder, program, arguments, calls=calls, path=path, inject=f"error={error}"
    )
    done = _finish(process, trace)
    assert "(INJECTED)" in done.trace, "the program never made the call"
    return done


def run_with_a_pause(
    folder: Path,
    program: str,
    *arguments: str,
    calls: str,
    path: str = "",
    meanwhile: Callable[[], None],
) -> TracedRun:
    """Run a program that stops after its first named call until the test has acted.

    Parameters
    ----------
    folder : Path
        Folder for the program and the trace.
    program : str
        Python source of the program.
    *arguments : str
        Arguments of the program.
    calls : str
        System calls, separated by commas; the first one stops the program.
    path : str, default=""
        The path as the program names it. Without one, a call on any path counts.
    meanwhile : Callable[[], None]
        What happens while the program is stopped.

    Returns
    -------
    TracedRun
        The output and the trace.
    """
    process, trace = _start(
        folder, program, arguments, calls=calls, path=path, inject="signal=SIGSTOP:when=1"
    )
    released = False
    try:
        limit = time.monotonic() + time_limit(120)
        while not (trace.is_file() and "--- stopped by SIGSTOP ---" in trace.read_text()):
            assert process.poll() is None, "the program ended without the call"
            assert time.monotonic() < limit, "the program never made the call"
            time.sleep(0.01)
        meanwhile()
        children = Path(f"/proc/{process.pid}/task/{process.pid}/children").read_text().split()
        assert len(children) == 1
        os.kill(int(children[0]), signal.SIGCONT)
        released = True
    finally:
        if not released:
            process.kill()
            process.wait()
    return _finish(process, trace)
