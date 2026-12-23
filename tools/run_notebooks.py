#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Execute every tracked notebook from a fresh kernel

"""Execute every tracked notebook, each in its own kernel, and fail on the first error of any.

The notebooks are found, not listed: every tracked ``*.ipynb`` file runs, so a new one runs from the
commit that adds it. The working directory is the notebook's own, as in Jupyter. The files stay as
they are; the outputs of the run are not written back.

A cell tagged ``skip-execution`` does not run. That is for a cell which prepares a hosted service,
such as the ``pip install`` for Colab; it would replace the package under test by the released one.

Usage: ``python tools/run_notebooks.py [notebook ...]``
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from collections.abc import Sequence
from importlib import import_module
from pathlib import Path

from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError, CellTimeoutError, DeadKernelError

ROOT = Path(__file__).resolve().parents[1]
#: The tag of a cell that does not run here.
SKIP_TAG = "skip-execution"
#: Seconds one cell may take.
CELL_TIMEOUT = 600


def tracked_notebooks(root: Path) -> list[str]:
    """List the tracked notebooks.

    Parameters
    ----------
    root : Path
        Root of the repository.

    Returns
    -------
    list[str]
        Every tracked notebook, relative to the root.
    """
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--", "*.ipynb"],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    return [name for name in listed.stdout.split("\0") if name]


def failure(path: Path, timeout: int = CELL_TIMEOUT) -> str | None:
    """Execute one notebook and tell what went wrong.

    Parameters
    ----------
    path : Path
        The notebook.
    timeout : int, default=CELL_TIMEOUT
        Seconds one cell may take.

    Returns
    -------
    str | None
        The failing cell with its traceback, or ``None`` when every cell ran.
    """
    # nbformat's functions carry no types, so mypy --strict refuses a plain call of them.
    client = NotebookClient(
        import_module("nbformat").read(path, as_version=4),
        timeout=timeout,
        kernel_name="python3",
        skip_cells_with_tag=SKIP_TAG,
        resources={"metadata": {"path": str(path.parent)}},
    )
    try:
        client.execute()
    except (CellExecutionError, CellTimeoutError, DeadKernelError) as error:
        return str(error)
    return None


def main(argv: Sequence[str] | None = None) -> int:
    """Execute the notebooks and report each with its time.

    Parameters
    ----------
    argv : Sequence[str] | None, default=None
        Command-line arguments; those of the process when omitted.

    Returns
    -------
    int
        0 when every notebook ran, 1 when one failed, 2 when there is none.
    """
    parser = argparse.ArgumentParser(description="Execute the tracked notebooks.")
    parser.add_argument(
        "notebooks", nargs="*", help="notebooks to run; every tracked one by default"
    )
    parser.add_argument("--root", type=Path, default=ROOT, help="root of the repository")
    parser.add_argument("--timeout", type=int, default=CELL_TIMEOUT, help="seconds for one cell")
    options = parser.parse_args(argv)
    names = options.notebooks or tracked_notebooks(options.root)
    if not names:
        print("run-notebooks: no tracked notebook", file=sys.stderr)
        return 2
    failed = []
    for name in names:
        started = time.monotonic()
        problem = failure(options.root / name, options.timeout)
        verdict = "ok" if problem is None else "FAILED"
        print(f"{name}: {verdict} ({time.monotonic() - started:.0f} s)", flush=True)
        if problem is not None:
            print(problem, file=sys.stderr, flush=True)
            failed.append(name)
    print(f"run-notebooks: {len(names) - len(failed)} of {len(names)} notebooks ran")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
