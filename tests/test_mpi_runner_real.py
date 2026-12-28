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
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tests.engine_requirement import require_engine
from tests.mpi_ranks import RUN_ON_MPI, RankRun, run_ranks, start_ranks
from tools.host_limits import time_limit

TUTORIAL = Path(__file__).resolve().parents[1] / "docs/tutorials/36_mpi_distributed.md"


@pytest.mark.parametrize("ranks", [1, 2, 3])
@pytest.mark.parametrize("case", ["chain", "equations", "three-inputs", "wide-spikes"])
def test_a_run_gives_what_the_python_backend_gives(tmp_path: Path, case: str, ranks: int) -> None:
    """Spikes, rates and voltages are the ones of a run in one process, to the last bit."""
    run = run_ranks(ranks, case, tmp_path)
    assert run.returncode == 0, run.output
    first = run.ranks[0]
    assert first["network"] == first["reference"]


def test_the_currents_are_added_in_the_order_of_the_network(tmp_path: Path) -> None:
    """The last bit of a sum of three depends on the order, wherever the spikes come from."""
    run = run_ranks(2, "three-inputs", tmp_path)
    assert run.returncode == 0, run.output
    target = run.ranks[0]["network"]["states"][2][0]
    assert target == run.ranks[0]["reference"]["states"][2][0]
    assert target["received"] == "0.6000000000000001"


@pytest.mark.parametrize("case", ["chain", "equations", "three-inputs"])
def test_every_rank_holds_the_whole_network_after_a_run(tmp_path: Path, case: str) -> None:
    """A rank also has the neurons and the delayed currents that the others have stepped."""
    run = run_ranks(3, case, tmp_path)
    assert run.returncode == 0, run.output
    for record in run.ranks:
        for part in ("voltages", "states", "in_flight"):
            assert record["network"][part] == record["reference"][part]


def test_a_projection_that_leaves_the_network_is_refused_on_every_rank(tmp_path: Path) -> None:
    """The network refuses it before the first step, as it does on the other backends."""
    run = run_ranks(3, "unregistered", tmp_path)
    assert run.returncode == 0, run.output
    message = "the target of a projection, population 'CountingNeuron', is not in this network"
    assert [record["error"] for record in run.ranks] == [["ValueError", message]] * 3
    assert [record["steps"] for record in run.ranks] == [[[0, 0, 0], [0, 0]]] * 3


@pytest.mark.parametrize("ranks", [1, 3])
def test_the_runner_alone_gives_and_takes_no_spikes_outside_the_network(
    tmp_path: Path, ranks: int
) -> None:
    """Without the check of the network only the delay of a leaving projection moves on."""
    run = run_ranks(ranks, "unregistered-on-the-runner", tmp_path)
    assert run.returncode == 0, run.output
    for record in run.ranks:
        network, reference = record["network"], record["reference"]
        assert network["voltages"] == reference["voltages"][:2]
        assert network["states"] == reference["states"][:2]
        assert network["in_flight"] == [True, False]
        assert reference["in_flight"] == [True]
    first = run.ranks[0]
    assert first["network"]["spikes"] == [*first["reference"]["spikes"], [[], []]]


def test_a_network_goes_on_after_a_run_on_several_ranks(tmp_path: Path) -> None:
    """Two runs on the ranks and one in Python are one longer run on every rank."""
    run = run_ranks(2, "chain-in-parts", tmp_path)
    assert run.returncode == 0, run.output
    first, second = run.ranks
    assert first["network"] == first["reference"]
    assert second["network"]["states"] == second["reference"]["states"]


def test_the_engine_steps_a_population_of_its_rank(tmp_path: Path) -> None:
    """A rank whose models the engine has gives the same spikes and voltages through it."""
    require_engine()
    run = run_ranks(2, "engine", tmp_path)
    assert run.returncode == 0, run.output
    first, second = run.ranks
    # Forty steps under MPI and twenty in Python: rank 1 has the engine for its population.
    assert first["network"].pop("python_steps") == [60, 20]
    assert second["network"]["python_steps"] == [20, 20]
    assert first["reference"].pop("python_steps") == [60, 60]
    assert first["network"] == first["reference"]
    assert len(first["reference"]["spikes"][1][0]) > 0
    assert second["network"]["voltages"] == second["reference"]["voltages"]


@pytest.mark.parametrize(
    ("ranks", "owners"), [(1, [0] * 5), (2, [0, 1, 0, 1, 0]), (7, [0, 1, 2, 3, 4])]
)
def test_the_populations_are_dealt_to_the_ranks_in_turn(
    tmp_path: Path, ranks: int, owners: list[int]
) -> None:
    """Each population is stepped by one rank; ranks without a population take part too."""
    run = run_ranks(ranks, "owners", tmp_path)
    assert run.returncode == 0, run.output
    assert run.ranks == [owners] * ranks


@pytest.mark.parametrize(
    ("case", "failing", "error"),
    [
        ("failing-neuron", 1, ["ArithmeticError", "this neuron takes two steps only"]),
        ("failing-monitor", 0, ["OSError", "this monitor is full"]),
        ("failing-last-monitor", 0, ["OSError", "this monitor is full"]),
        ("leaving-neuron", 1, ["SystemExit", "this neuron ends the program"]),
        (
            "graded-spikes",
            1,
            [
                "ValueError",
                "the spikes of population 'graded' are not whole numbers from -128 to 127, "
                "which is what the ranks exchange; use backend='python'",
            ],
        ),
        (
            "watched-on-the-last-rank",
            2,
            [
                "NotImplementedError",
                "state monitors are not supported by the MPI backend; use backend='python'",
            ],
        ),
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


@pytest.mark.parametrize(
    ("case", "cause", "steps"),
    [
        ("locked-neuron", "TypeError", 0),
        ("locking-neuron", "TypeError", 10),
    ],
)
def test_a_neuron_that_cannot_reach_the_other_ranks_is_refused(
    tmp_path: Path, case: str, cause: str, steps: int
) -> None:
    """All ranks learn of it: before the first step, or after a run that made it so."""
    run = run_ranks(2, case, tmp_path)
    assert run.returncode == 0, run.output
    message = (
        "the neurons of population 'locked' hold state that cannot be sent to another rank; "
        "use backend='python'"
    )
    owner = run.ranks[1]
    assert owner["error"] == ["StateCannotTravel", message]
    assert owner["cause"][0] == cause
    assert owner["steps"][1] == [steps, steps]
    told = ["RuntimeError", "rank 1 stopped this run; the error is reported there"]
    assert run.ranks[0]["error"] == (owner["error"] if steps == 0 else told)


def test_a_neuron_that_one_rank_alone_cannot_send_stops_all_before_the_first_step(
    tmp_path: Path,
) -> None:
    """The ranks may build different neurons; the first two do not begin without the last."""
    run = run_ranks(3, "half-locked-neuron", tmp_path)
    assert run.returncode == 0, run.output
    told = ["RuntimeError", "rank 2 stopped this run; the error is reported there"]
    assert [record["error"] for record in run.ranks[:2]] == [told, told]
    assert run.ranks[2]["error"][0] == "StateCannotTravel"
    assert [record["steps"] for record in run.ranks] == [[[0, 0], [0, 0]]] * 3


def test_a_neuron_that_does_not_take_the_state_is_an_error_on_every_rank(tmp_path: Path) -> None:
    """Two of three ranks fail after the last step; the one that stepped the neuron learns of it."""
    run = run_ranks(3, "declining-neuron", tmp_path)
    assert run.returncode == 0, run.output
    declined = ["LookupError", "this neuron takes no state"]
    told = ["RuntimeError", "rank 1 stopped this run; the error is reported there"]
    assert [record["error"] for record in run.ranks] == [told, declined, declined]


def test_ranks_with_other_delays_all_learn_of_it(tmp_path: Path) -> None:
    """The delayed currents of a projection fit no rank that has built it with another delay."""
    run = run_ranks(3, "differing-delays", tmp_path)
    assert run.returncode == 0, run.output
    refused = ["ValueError", "the state belongs to a projection with other delays"]
    told = ["RuntimeError", "rank 0 stopped this run; the error is reported there"]
    assert [record["error"] for record in run.ranks] == [refused, told, refused]


def test_such_a_neuron_runs_on_a_single_rank(tmp_path: Path) -> None:
    """Nothing has to travel where one process steps everything."""
    run = run_ranks(1, "locked-neuron", tmp_path)
    assert run.returncode == 0, run.output
    assert run.ranks == [{"error": None}]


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


@pytest.mark.parametrize("ranks", [1, 3])
def test_the_program_of_the_tutorial_prints_what_the_page_states(
    tmp_path: Path, ranks: int
) -> None:
    """The page says that the output does not depend on the number of ranks."""
    page = TUTORIAL.read_text(encoding="utf-8")
    source = re.findall(r"^```python\n(.*?)^```$", page, re.M | re.S)[0]
    stated = re.findall(r"^```text\n(.*?)^```$", page, re.M | re.S)[0]
    program = tmp_path / "ring.py"
    program.write_text(source, encoding="utf-8")
    finished = start_ranks(ranks, str(program))
    assert finished.returncode == 0, finished.stderr
    assert finished.stdout == stated
