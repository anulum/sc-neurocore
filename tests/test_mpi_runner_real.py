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

import numpy as np
import pytest

from tests.mpi_ranks import RUN_ON_MPI, RankRun, run_ranks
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


@pytest.mark.parametrize(
    ("case", "failing", "error"),
    [
        ("failing-neuron", 1, ["ArithmeticError", "this neuron takes two steps only"]),
        ("failing-monitor", 0, ["OSError", "this monitor is full"]),
        ("failing-last-monitor", 0, ["OSError", "this monitor is full"]),
    ],
)
def test_an_error_on_one_rank_ends_the_run_on_all(
    tmp_path: Path, case: str, failing: int, error: list[str]
) -> None:
    """The rank raises its error and the others say which rank it was; none waits for ever."""
    run = run_ranks(3, case, tmp_path)
    assert run.returncode == 0, run.output
    told = f"rank {failing} stopped this run; the error is reported there"
    for rank, record in enumerate(run.ranks):
        assert record["error"] == (error if rank == failing else ["RuntimeError", told])


def drawn_by_its_owner(run: RankRun) -> list[list[list[float]]]:
    """Return what each population drew in each run, as the rank that steps it holds it."""
    return [
        [draws[rank] for rank, draws in enumerate(populations)]
        for populations in zip(*(record["drawn"] for record in run.ranks), strict=True)
    ]


def test_later_runs_go_on_with_the_draws_of_the_first(tmp_path: Path) -> None:
    """A model that draws from NumPy's own generator does not see the same numbers again."""
    whole, parts = tmp_path / "whole", tmp_path / "parts"
    whole.mkdir()
    parts.mkdir()
    once, twice = run_ranks(2, "draws-once", whole), run_ranks(2, "draws-twice", parts)
    assert (once.returncode, twice.returncode) == (0, 0), once.output + twice.output
    after_two, after_six = drawn_by_its_owner(twice)
    assert [after_six] == drawn_by_its_owner(once)
    assert after_two != after_six
    assert after_six[0] != after_six[1]


def test_a_run_leaves_the_draws_of_the_caller_alone(tmp_path: Path) -> None:
    """The caller seeds NumPy with 11 before the runs and gets the first number of that seed."""
    run = run_ranks(2, "draws-twice", tmp_path)
    assert run.returncode == 0, run.output
    expected = float(np.random.RandomState(11).random_sample())
    assert [record["next"] for record in run.ranks] == [expected, expected]


@pytest.mark.parametrize("case", ["draws-of-the-last-seed", "draws-of-a-large-seed"])
def test_every_seed_of_a_network_runs_on_every_rank(tmp_path: Path, case: str) -> None:
    """A seed that the Python backend takes is not too large for the last rank."""
    run = run_ranks(2, case, tmp_path)
    assert run.returncode == 0, run.output
    ((first, second),) = drawn_by_its_owner(run)
    assert len({*first, *second}) == 4
    assert all(0.0 <= value < 1.0 for value in first + second)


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
