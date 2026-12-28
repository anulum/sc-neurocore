# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — start a test program on several MPI ranks

"""Start a test program on several MPI ranks and read what each rank wrote."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from tools.host_limits import time_limit

#: The program every rank runs: ``network_ranks.py CASE FOLDER``.
NETWORK_RANKS = Path(__file__).parent / "_mpi_helpers" / "network_ranks.py"
#: The same for the arrays of the driver.
DRIVER_RANKS = NETWORK_RANKS.with_name("driver_ranks.py")

#: Asks for the MPI backend and the driver in one process and prints what they say.
RUN_ON_MPI = """
import json
import warnings
with warnings.catch_warnings(record=True) as told:
    warnings.simplefilter("always")
    from sc_neurocore.accel.mpi_driver import MPIDriver
from sc_neurocore.network import HAS_MPI, Network, Population
found = {
    "has_mpi": HAS_MPI,
    "driver_ranks": MPIDriver().size,
    "driver_warning": [str(item.message) for item in told if "mpi4py" in str(item.message)],
}
try:
    Network(Population("LapicqueNeuron", 2)).run(0.005, backend="mpi")
except RuntimeError as error:
    found |= {"error": str(error), "cause": type(error.__cause__).__name__}
print(json.dumps(found))
"""


@dataclass(frozen=True)
class RankRun:
    """What a program on several ranks left behind.

    Attributes
    ----------
    returncode : int
        Exit status of the launcher.
    output : str
        Everything the ranks and the launcher printed.
    ranks : list[Any]
        What each rank wrote, in the order of the ranks; None for a rank that wrote nothing.
    """

    returncode: int
    output: str
    ranks: list[Any]


def start_ranks(ranks: int, *arguments: str) -> subprocess.CompletedProcess[str]:
    """Run a Python program on *ranks* MPI ranks and return how it ended.

    The test is skipped where the launcher or ``mpi4py`` is missing. The launcher
    ends all ranks when the time limit is over, so a run that hangs is an error.

    Parameters
    ----------
    ranks : int
        Number of processes.
    *arguments : str
        The path of the program and its arguments.

    Returns
    -------
    subprocess.CompletedProcess[str]
        Exit status of the launcher and what it and the ranks printed.
    """
    pytest.importorskip("mpi4py")
    launcher = shutil.which("mpirun")
    if launcher is None:
        pytest.skip("mpirun is not on the PATH: install openmpi-bin")
    # Open MPI reads its options from the environment too; other launchers ignore these.
    environment = {
        **os.environ,
        "OMPI_ALLOW_RUN_AS_ROOT": "1",
        "OMPI_ALLOW_RUN_AS_ROOT_CONFIRM": "1",
        "OMPI_MCA_rmaps_base_oversubscribe": "1",
        "OMPI_MCA_hwloc_base_binding_policy": "none",
        "OMPI_MCA_mpi_yield_when_idle": "1",
    }
    return subprocess.run(
        [launcher, "-n", str(ranks), sys.executable, *arguments],
        capture_output=True,
        text=True,
        env=environment,
        timeout=time_limit(60),
        check=False,
    )


def run_ranks(ranks: int, case: str, folder: Path, program: Path = NETWORK_RANKS) -> RankRun:
    """Run one case of a program on *ranks* MPI ranks.

    Parameters
    ----------
    ranks : int
        Number of processes.
    case : str
        Name of the case in the program.
    folder : Path
        Empty folder for what the ranks write.
    program : Path, default=NETWORK_RANKS
        The program that every rank runs.

    Returns
    -------
    RankRun
        Exit status, output and the record of each rank.
    """
    finished = start_ranks(ranks, str(program), case, str(folder))
    records = [folder / f"rank_{rank}.json" for rank in range(ranks)]
    return RankRun(
        finished.returncode,
        finished.stdout + finished.stderr,
        [json.loads(path.read_text()) if path.is_file() else None for path in records],
    )
