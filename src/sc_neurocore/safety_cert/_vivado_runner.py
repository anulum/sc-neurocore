# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Vivado process runner for Zynq route evidence

"""Run a Vivado batch job on a POSIX host and collect the requested evidence.

The batch runner gives each HDL tool its own directory and process group.
The Vivado adapter supplies its Tcl arguments. Report interpretation belongs to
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

from sc_neurocore.safety_cert._vivado_diagnostics import vivado_log_excerpt


def _execute(command: list[str], root: Path, timeout: float) -> str | None:
    """Run one command in ``root`` on a POSIX host and stop its whole process group on timeout.

    Parameters
    ----------
    command : list[str]
        Executable and arguments. Both streams go to the tool's log.
    root : Path
        Scratch working directory of the run.
    timeout : float
        Wall-clock limit after which the command's process group receives SIGKILL.

    Returns
    -------
    str | None
        None for exit status 0. A failure identifies a launch error, a timeout
        or the exit status with the first errors and final output from the tool.
    """
    name = Path(command[0]).name
    log = root / f"{name}.log"
    # A process stopped by SIGKILL cannot remove its intermediate files.
    environment = dict(os.environ, TMPDIR=str(root), TEMP=str(root), TMP=str(root))
    with log.open("wb") as output:
        try:
            process = subprocess.Popen(
                command,
                cwd=root,
                env=environment,
                stdout=output,
                stderr=subprocess.STDOUT,
                start_new_session=True,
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
                return f"{name.capitalize()} exceeded {timeout} seconds"
    if code == 0:
        return None
    return f"{name.capitalize()} exited {code}: {vivado_log_excerpt(log)}"


def run_hdl_batch(
    executable: str | None,
    inputs: Mapping[str, bytes],
    arguments: Sequence[str],
    reports: Sequence[str],
    timeout_seconds: float,
) -> tuple[str | None, dict[str, bytes]] | None:
    """Run an HDL tool in a fresh directory and collect its reports even on failure.

    The child uses the same directory for temporary files. Any intermediates
    left behind on timeout are removed with the working directory.

    Parameters
    ----------
    executable : str | None
        Path returned by the caller's tool lookup, or None if unavailable.
    inputs : Mapping[str, bytes]
        File names and exact bytes to supply to the tool.
    arguments : Sequence[str]
        Tool arguments after the executable, passed without a shell.
    reports : Sequence[str]
        Files to retrieve. Include ``<executable name>.log`` for the combined output.
    timeout_seconds : float
        Wall-clock budget for the process group.

    Returns
    -------
    tuple[str | None, dict[str, bytes]] | None
        None if unavailable. Otherwise the failure diagnosis (None on success)
        and every requested report that exists.

    Raises
    ------
    ValueError
        An input or report name is not a single file name.
    """
    if executable is None:
        return None
    tool = Path(executable).absolute()
    for name in (*inputs, *reports):
        if not name or Path(name).name != name or name == "..":
            raise ValueError(f"Expected a single file name, got {name!r}")
    with tempfile.TemporaryDirectory(prefix=f"scn-{tool.name}-route-") as scratch:
        root = Path(scratch)
        for name, content in inputs.items():
            (root / name).write_bytes(content)
        failure = _execute([str(tool), *arguments], root, timeout_seconds)
        written = {name: (root / name).read_bytes() for name in reports if (root / name).is_file()}
    return failure, written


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
    inputs : Mapping[str, bytes]
        Files written into the scratch directory, keyed by a single file name.
    arguments : Sequence[str]
        Arguments passed to the Tcl script after ``-tclargs``.
    reports : Sequence[str]
        Single file names the script may write. Each present report is returned.
    timeout_seconds : float
        Wall-clock limit of the run; the process group is stopped when it passes.

    Returns
    -------
    tuple[str | None, dict[str, bytes]] | None
        None when Vivado is absent from PATH. Otherwise the failure diagnosis
        (None for exit status 0) and the bytes of every report the run wrote.
        A non-zero exit includes up to 600 bytes of output, with errors first.
    """
    return run_hdl_batch(
        shutil.which("vivado"), inputs, vivado_arguments(arguments), reports, timeout_seconds
    )
