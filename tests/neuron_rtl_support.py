# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Icarus runs of generated neurons

"""Run generated Verilog with Icarus and read what its bench prints."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest
from tools.host_limits import time_limit

needs_icarus = pytest.mark.skipif(
    shutil.which("iverilog") is None or shutil.which("vvp") is None,
    reason="Icarus Verilog runs the generated circuit",
)


def build(directory: Path, bench: str, *sources: str) -> list[str]:
    """Compile the module ``bench`` over the given sources and return its command.

    Parameters
    ----------
    directory : Path
        Folder for the files of this circuit.
    bench : str
        Verilog source of a module named ``bench``.
    *sources : str
        Verilog sources of the circuit.

    Returns
    -------
    list of str
        Command that runs the circuit in ``directory``. A port that is missing, left
        open by a typing error or of another width makes Icarus write a message, and
        any message fails the test.
    """
    files = []
    for index, source in enumerate((bench, *sources)):
        path = directory / f"source_{index}.v"
        path.write_text(source, encoding="utf-8")
        files.append(path.name)
    built = subprocess.run(
        ["iverilog", "-g2012", "-Wimplicit", "-s", "bench", "-o", "bench.vvp", *files],
        cwd=directory,
        capture_output=True,
        text=True,
        check=False,
        timeout=time_limit(60),
    )
    assert (built.returncode, built.stderr) == (0, "")
    return ["vvp", "-n", "bench.vvp"]


def simulate(directory: Path, bench: str, *sources: str) -> list[str]:
    """Return the lines printed by the module ``bench`` over the given sources.

    Parameters
    ----------
    directory : Path
        Folder for the files of this run.
    bench : str
        Verilog source of a module named ``bench`` that ends with ``$finish(0)``.
    *sources : str
        Verilog sources of the circuit.

    Returns
    -------
    list of str
        Printed lines.
    """
    run = subprocess.run(
        build(directory, bench, *sources),
        cwd=directory,
        capture_output=True,
        text=True,
        check=True,
        timeout=time_limit(60),
    )
    return run.stdout.splitlines()
