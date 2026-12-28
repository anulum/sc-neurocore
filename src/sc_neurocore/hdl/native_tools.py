# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Native HDL tool execution

"""Run local verification tools independently of the Studio interface."""

from __future__ import annotations

import subprocess  # nosec B404
from pathlib import Path


class NativeExecutionError(RuntimeError):
    """Raised when a native command cannot start, fails or exceeds its time budget."""


def absolute_tool_path(path: str | None) -> str | None:
    """Anchor a tool lookup before changing the child process working directory.

    Parameters
    ----------
    path : str | None
        Search result from the caller's tool lookup, possibly relative to its
        current directory.

    Returns
    -------
    str | None
        Absolute path preserving the selected launcher name and symbolic links,
        or None when the search found no executable.
    """
    return None if path is None else str(Path(path).absolute())


def run_native_command(
    command: list[str], *, timeout_seconds: float, accepted_codes: tuple[int, ...] = (0,)
) -> subprocess.CompletedProcess[str]:
    """Run ``command`` without a shell and require an accepted process status.

    Parameters
    ----------
    command : list[str]
        Executable and ordered arguments.
    timeout_seconds : float
        Wall-clock limit for the invocation.
    accepted_codes : tuple[int, ...], default=(0,)
        Exit statuses to return to the caller for interpretation.

    Returns
    -------
    subprocess.CompletedProcess[str]
        The finished command and its output, read as UTF-8; a byte that is no part
        of it becomes the replacement character.

    Raises
    ------
    NativeExecutionError
        The command cannot be started, does not end in time or ends with another
        status.
    """
    try:
        completed = subprocess.run(  # nosec B603
            command,
            capture_output=True,
            check=False,
            shell=False,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_seconds,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise NativeExecutionError(f"Native command failed: {Path(command[0]).name}.") from exc
    if completed.returncode not in accepted_codes:
        detail = (completed.stderr or completed.stdout).strip().replace("\n", " ")[:500]
        raise NativeExecutionError(
            f"Native command {Path(command[0]).name!r} exited {completed.returncode}: {detail}"
        )
    return completed


def native_tool_version(path: str, name: str) -> str:
    """Return the first version line a tool prints, or a stable placeholder.

    Parameters
    ----------
    path : str
        The tool's executable.
    name : str
        Its name, which decides how it is asked for its version.

    Returns
    -------
    str
        At most 200 characters of the first line, or ``available-version-unreported``
        for a tool that prints nothing, fails or cannot be started.
    """
    argument = "-V" if name in {"iverilog", "vvp"} else "--version"
    try:
        completed = run_native_command([path, argument], timeout_seconds=5)
    except NativeExecutionError:
        return "available-version-unreported"
    lines = (completed.stdout + "\n" + completed.stderr).strip().splitlines()
    return lines[0][:200] if lines else "available-version-unreported"
