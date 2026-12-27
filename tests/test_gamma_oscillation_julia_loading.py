# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Which gamma circuits load Julia

"""Only a gamma circuit that asks for the Julia kernel loads Julia.

Importing ``juliacall`` resolves a Julia environment and installs one where none is. Every case
runs in an interpreter of its own with an empty ``juliapkg`` project and without downloads, so a
circuit that reaches for Julia shows it.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CHILD = """
import json
import sys

from sc_neurocore.network.gamma_oscillation import PINGCircuit

try:
    PINGCircuit(backend=sys.argv[1]).step(dt=0.1)
    refusal = ""
except RuntimeError as error:
    refusal = str(error)
roots = {name.partition(".")[0] for name in sys.modules}
print(json.dumps({"refusal": refusal, "julia": sorted(roots & {"juliacall", "juliapkg"})}))
"""


def _build_and_step(backend: str, project: Path) -> tuple[str, list[str]]:
    """Build and step a circuit in a fresh interpreter that finds no Julia.

    Parameters
    ----------
    backend : str
        The kernel the circuit asks for.
    project : Path
        Folder of the empty Julia project.

    Returns
    -------
    tuple[str, list[str]]
        The refusal, empty when there was none, and the Julia packages that were loaded.
    """
    # a host that names its own Julia would pass by the empty project
    named = {"PYTHON_JULIACALL_EXE", "PYTHON_JULIACALL_PROJECT"}
    environment = {
        **{name: value for name, value in os.environ.items() if name not in named},
        "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), os.environ.get("PYTHONPATH", "")]),
        "PYTHON_JULIAPKG_PROJECT": str(project),
        "PYTHON_JULIAPKG_OFFLINE": "yes",
        # a host whose Julia depot holds the packages would build the project from it
        "PYTHON_JULIAPKG_EXE": str(project / "no-julia-here"),
    }
    child = subprocess.run(
        [sys.executable, "-c", CHILD, backend],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=True,
    )
    report = json.loads(child.stdout.splitlines()[-1])
    return str(report["refusal"]), [str(name) for name in report["julia"]]


@pytest.mark.parametrize("backend", ["python", "auto"])
def test_a_circuit_without_the_julia_kernel_loads_no_julia(backend: str, tmp_path: Path) -> None:
    """The NumPy kernel and the automatic choice leave Julia alone.

    Parameters
    ----------
    backend : str
        The kernel the circuit asks for.
    tmp_path : Path
        Folder for the empty Julia project.
    """
    project = tmp_path / "juliapkg"
    assert _build_and_step(backend, project) == ("", [])
    assert not project.exists()


def test_a_circuit_that_names_the_julia_kernel_refuses_without_it(tmp_path: Path) -> None:
    """A named kernel that cannot be loaded is refused, not replaced by another one.

    Parameters
    ----------
    tmp_path : Path
        Folder for the empty Julia project.
    """
    refusal, _ = _build_and_step("julia", tmp_path / "juliapkg")
    assert refusal == "backend='julia' requested but julia kernel is not available"
