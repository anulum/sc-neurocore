# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Yosys synthesis

"""Run Yosys and its mapping tools without an interactive terminal."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import tempfile
from collections.abc import Callable, Sequence
from contextlib import ExitStack, suppress
from pathlib import Path

# ABC reads a line containing its script path. On a narrow terminal the line
# can wrap and leave the mapper waiting for more input, even without a tty.
YOSYS_COLUMNS = "4096"

# ABC splits its script path at whitespace. A Make recipe can pass the
# directory itself to Yosys, keeping the user's choice of temporary disk.
YOSYS_MAKE_COMMAND = (
    'case "$${TMPDIR-}" in *[[:space:]]*) exec 3<"$$TMPDIR"; '
    "test -d /dev/fd/3 || exit 1; export TMPDIR=/dev/fd/3;; esac; "
    f"COLUMNS={YOSYS_COLUMNS} yosys"
)


def _stop_mapping(process: subprocess.Popen[str], *, symbiyosys: bool) -> None:
    """Stop Yosys and ABC together or let SymbiYosys stop its separate job groups."""
    if os.name == "posix":
        if symbiyosys:
            # SymbiYosys forwards SIGTERM to its readers and solvers. SIGKILL
            # on the supervisor alone would leave those process groups alive.
            process.terminate()
            try:
                process.communicate(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
        else:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
    else:
        taskkill = Path(os.environ["SYSTEMROOT"]) / "System32" / "taskkill.exe"
        with suppress(OSError, subprocess.TimeoutExpired):
            subprocess.run(
                [str(taskkill), "/PID", str(process.pid), "/T", "/F"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=30,
                check=False,
            )
        process.kill()


def run_yosys(
    command: Sequence[str],
    *,
    timeout: float | None,
    cwd: str | Path | None = None,
    capture_output: bool = True,
    check: bool = False,
    preexec_fn: Callable[[], object] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a Yosys command with its own scratch directory and terminal width.

    Parameters
    ----------
    command : Sequence[str]
        Resolved Yosys or SymbiYosys executable and its arguments.
    timeout : float | None
        Time in seconds to wait for output, or None for no limit. On POSIX,
        allow SymbiYosys up to three more seconds to shut down its jobs.
    cwd : str | Path | None, default=None
        Directory for the design and its outputs. Defaults to the current directory.
    capture_output : bool, default=True
        Capture both streams as UTF-8 with replacement for invalid bytes. When
        false, let the tool write directly to the caller's streams.
    check : bool, default=False
        Raise an exception if Yosys exits with a nonzero status.
    preexec_fn : Callable[[], object] | None, default=None
        Optional function to apply process limits before execution on POSIX.

    Returns
    -------
    subprocess.CompletedProcess[str]
        Exit status and the two streams when captured.

    Raises
    ------
    OSError
        The executable, working directory or temporary directory is inaccessible.
    subprocess.CalledProcessError
        The command failed and checking was requested.
    subprocess.TimeoutExpired
        The allotted time ran out. Stop the mapper as well as Yosys before
        discarding their temporary files.
    BaseException
        Re-raise interruptions and other errors during communication after
        stopping the tool group.
    """
    stream = subprocess.PIPE if capture_output else None
    symbiyosys = Path(command[0]).stem.casefold() == "sby"
    with ExitStack() as resources:
        scratch = resources.enter_context(tempfile.TemporaryDirectory(prefix="scn-yosys-"))
        if sys.platform == "linux" and any(char.isspace() for char in scratch):
            # SymbiYosys closes inherited descriptors before it starts Yosys.
            # Keep the directory open in this process until all tools stop.
            descriptor = os.open(scratch, os.O_RDONLY | os.O_DIRECTORY)
            resources.callback(os.close, descriptor)
            scratch = f"/proc/{os.getpid()}/fd/{descriptor}"
            os.stat(scratch)
        env = {
            **os.environ,
            "COLUMNS": YOSYS_COLUMNS,
            "TMPDIR": scratch,
            "TEMP": scratch,
            "TMP": scratch,
        }
        if symbiyosys:
            # Solvers start in job subdirectories. Anchor relative search
            # paths before the first directory change, preserving symlinks.
            env["PATH"] = os.pathsep.join(str(Path(p).absolute()) for p in os.get_exec_path())
        with subprocess.Popen(
            list(command),
            cwd=cwd,
            env=env,
            stdout=stream,
            stderr=stream,
            encoding="utf-8",
            errors="replace",
            preexec_fn=preexec_fn,
            start_new_session=os.name == "posix",
        ) as process:
            try:
                output, errors = process.communicate(timeout=timeout)
            except BaseException:
                _stop_mapping(process, symbiyosys=symbiyosys)
                raise
    result = subprocess.CompletedProcess(process.args, process.returncode, output, errors)
    if check:
        result.check_returncode()
    return result
