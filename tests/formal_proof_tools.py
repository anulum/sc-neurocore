# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — the installed proof tools of the tests

"""Ask for the installed SymbiYosys, Yosys and Yices, and place other programs before them."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from sc_neurocore.compiler.formal_property_check import formal_tools_available

_AVAILABLE = formal_tools_available("yices")
if not _AVAILABLE and os.environ.get("SC_NEUROCORE_REQUIRE_FPGA_TOOLS") == "1":
    raise RuntimeError("this job requires sby, yosys and yices-smt2 on PATH")

needs_proofs = pytest.mark.skipif(
    not _AVAILABLE,
    reason="sby, yosys and yices-smt2 are not all on PATH; the test jobs of CI install them",
)


def proof_run(folder: Path, job: str) -> str:
    """Run a SymbiYosys job in its folder and return what it printed.

    Parameters
    ----------
    folder : Path
        Directory that holds the job and the files that it names.
    job : str
        File name of the job.

    Returns
    -------
    str
        Standard output of the run.
    """
    command = ["sby", "-f", job]
    return subprocess.run(command, cwd=folder, capture_output=True, text=True, check=False).stdout


def program_before(folder: Path, monkeypatch: pytest.MonkeyPatch, name: str, text: str) -> None:
    """Place a program of the given text before the installed one of the same name.

    Parameters
    ----------
    folder : Path
        Directory that receives the program and goes to the front of ``PATH``.
    monkeypatch : pytest.MonkeyPatch
        Fixture that restores ``PATH`` after the test.
    name : str
        Name of the program.
    text : str
        Content of the executable file.
    """
    folder.mkdir()
    program = folder / name
    program.write_text(text, encoding="utf-8")
    program.chmod(0o755)
    monkeypatch.setenv("PATH", f"{folder}{os.pathsep}{os.environ['PATH']}")
