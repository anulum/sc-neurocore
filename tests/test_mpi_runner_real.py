# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — the MPI backend on real ranks

"""The MPI backend on real ranks, started with ``mpirun``.

Every test runs a network of ``tests/_mpi_helpers/network_ranks.py`` on one or
more processes and reads what each of them holds afterwards.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.mpi_ranks import RUN_ON_MPI, run_ranks
from tools.host_limits import time_limit


@pytest.mark.parametrize("ranks", [1, 2, 3])
@pytest.mark.parametrize("case", ["chain", "equations", "three-inputs", "unregistered"])
def test_a_run_gives_what_the_python_backend_gives(tmp_path: Path, case: str, ranks: int) -> None:
    """The monitors of rank 0 hold the spikes and rates of a run in one process."""
    run = run_ranks(ranks, case, tmp_path)
    assert run.returncode == 0, run.output
    first = run.ranks[0]
    for part in ("spikes", "rates"):
        assert first["network"][part] == first["reference"][part]


def test_the_currents_are_added_in_the_order_of_the_network(tmp_path: Path) -> None:
    """The last bit of a sum of three depends on the order, wherever the spikes come from."""
    run = run_ranks(2, "three-inputs", tmp_path)
    assert run.returncode == 0, run.output
    target = run.ranks[0]["network"]["states"][2][0]
    assert target == run.ranks[0]["reference"]["states"][2][0]
    assert target["received"] == "0.6000000000000001"


def test_without_an_mpi_library_the_package_loads_and_the_backend_says_so(tmp_path: Path) -> None:
    """``mpi4py`` is a wheel that loads the library of the host, and here there is none."""
    pytest.importorskip("mpi4py")
    finished = subprocess.run(
        [sys.executable, "-c", RUN_ON_MPI],
        capture_output=True,
        text=True,
        env={**os.environ, "MPI4PY_LIBMPI": str(tmp_path / "absent.so")},
        timeout=time_limit(60),
        check=False,
    )
    assert finished.returncode == 0, finished.stderr
    assert json.loads(finished.stdout) == {
        "has_mpi": False,
        "driver_ranks": 1,
        "driver_warning": [
            "mpi4py finds no MPI library. Distributed computing disabled. "
            "Install Open MPI, MPICH or another MPI."
        ],
        "error": (
            "mpi4py is installed but finds no MPI library: install Open MPI, MPICH or another MPI"
        ),
        "cause": "RuntimeError",
    }
