# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Vivado process runner for Zynq route evidence

"""Run one Vivado batch job in scratch on a POSIX host and return its exit diagnosis and reports.

Vivado runs as its own session, so a time limit stops the whole process group it starts. Only finding,
starting and waiting on a real Vivado needs Vivado; the process handling itself is exercised with real
processes, and every report the run writes is judged by
:mod:`sc_neurocore.safety_cert._vivado_route_evidence`.
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path


def _execute(command: list[str], root: Path, timeout: float) -> str | None:
    """Run one command in ``root`` on a POSIX host and stop its whole process group on timeout.

    Parameters
    ----------
    command : list of str
        Executable and arguments; the output of both streams goes to ``root / "vivado.log"``.
    root : Path
        Scratch working directory of the run.
    timeout : float
        Wall-clock limit; when it passes, the command's process group receives SIGKILL.

    Returns
    -------
    str or None
        None for exit status 0; otherwise why the command could not start, that it ran out of
        time, or its exit status with the last 600 bytes of its output.
    """
    log = root / "vivado.log"
    with log.open("wb") as output:
        try:
            process = subprocess.Popen(
                command, cwd=root, stdout=output, stderr=subprocess.STDOUT, start_new_session=True
            )
        except OSError as error:
            return str(error)
        with process:
            try:
                code = process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                return f"Vivado exceeded {timeout} seconds"
    if code == 0:
        return None
    with log.open("rb") as log_file:
        log_file.seek(max(0, log.stat().st_size - 600))
        return f"Vivado exited {code}: {log_file.read().decode('utf-8', errors='replace').strip()}"


def vivado_arguments(arguments: Sequence[str]) -> list[str]:
    """Return the exact batch invocation arguments for the retained Tcl script."""
    return [
        "-mode",
        "batch",
        "-nojournal",
        "-nolog",
        "-source",
        "route.tcl",
        "-tclargs",
        *arguments,
    ]


def run_vivado(
    inputs: Mapping[str, bytes],
    arguments: Sequence[str],
    reports: Sequence[str],
    timeout_seconds: float,
) -> tuple[str | None, dict[str, bytes]] | None:
    """Run Vivado in batch mode on the given inputs in a scratch directory.

    Parameters
    ----------
    inputs : mapping of str to bytes
        Files written into the scratch directory before the run, by name.
    arguments : sequence of str
        Arguments passed to the Tcl script after ``-tclargs``.
    reports : sequence of str
        Report names the script may write; each one present after the run is returned.
    timeout_seconds : float
        Wall-clock limit of the run; the process group is stopped when it passes.

    Returns
    -------
    tuple of (str or None, dict of str to bytes) or None
        None when Vivado is not on the PATH; otherwise the failure diagnosis (None for exit
        status 0) and the bytes of every report the run wrote.
    """
    tool = shutil.which("vivado")
    if tool is None:
        return None
    with tempfile.TemporaryDirectory(prefix="scn-vivado-route-") as scratch:
        root = Path(scratch)
        for name, content in inputs.items():
            (root / name).write_bytes(content)
        failure = _execute([tool, *vivado_arguments(arguments)], root, timeout_seconds)
        written = {name: (root / name).read_bytes() for name in reports if (root / name).is_file()}
    return failure, written
