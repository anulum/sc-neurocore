# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — What a network keeps of a run in the engine

"""A run in the engine leaves spikes, voltages and delayed current as the Python loop does.

The source of the network fires without input. The published catalogue has no such model that the
engine run accepts, so the network lives in an installation with one more model
(:mod:`tests.network_added_models_installation`); the engine that computes it is the installed one.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests.engine_requirement import require_engine
from tests.network_added_models import CazellesMap
from tests.network_added_models_installation import added_models_installation
from tests.studio_linked_installation import run_in_installation

#: Weights of the synapses from the two sources to the three targets, by source and target.
WEIGHTS = {(0, 0): 30.0, (0, 1): 8.0, (1, 1): 8.0, (1, 2): 14.0}

#: Run the network once for every plan. A plan is the delay of the projection and the runs that
#: follow each other, as steps and backend. Only the Python loop prints its progress.
PLANS = """
import contextlib
import io
import json
import sys

import numpy as np

from sc_neurocore.network import Network, Population, Projection, SpikeMonitor

reports = []
for delay, runs in json.loads(sys.argv[1]):
    source, target = Population("CazellesMap", 2), Population("SCLapicqueLIFNeuron", 3)
    wiring = np.array([0, 2, 4]), np.array([0, 1, 1, 2]), np.array([30.0, 8.0, 8.0, 14.0])
    projection = Projection(source, target, 1.0, topology=wiring, delay=delay)
    monitors = SpikeMonitor(source), SpikeMonitor(target)
    network = Network(source, target, projection, *monitors)
    loops = []
    for steps, backend in runs:
        shown = io.StringIO()
        with contextlib.redirect_stdout(shown):
            try:
                network.run(steps / 1000, dt=0.001, backend=backend, progress=True)
                loops.append("python" if shown.getvalue() else "native")
            except NotImplementedError as refusal:
                loops.append(str(refusal))
    spikes = [
        sorted(zip(*(column.tolist() for column in monitor.raster_data()), strict=True))
        for monitor in monitors
    ]
    neurons = [[neuron.v for neuron in population.neurons] for population in (source, target)]
    voltages = [population.voltages.tolist() for population in (source, target)]
    reports.append({"loops": loops, "spikes": spikes, "neurons": neurons, "voltages": voltages})
print(json.dumps({"reports": reports}))
"""

#: Take over the clock of an earlier network, then run each loop up to the first spike.
TAKEN_OVER = """
import json

import numpy as np

from sc_neurocore.network import Network, Population, SpikeMonitor

reports = []
for backend in ("python", "rust"):
    population = Population("CazellesMap", 2)
    monitor = SpikeMonitor(population)
    network = Network(population, monitor)
    network.continue_from(40, 0.001, {population: np.zeros(2)})
    network.run(0.056, dt=0.001, backend=backend)
    steps, neurons = (column.tolist() for column in monitor.raster_data())
    last = network.last_spikes(population).tolist()
    reports.append([steps, neurons, last, network.elapsed_steps])
print(json.dumps({"reports": reports}))
"""

Plan = tuple[int, list[tuple[int, str]]]


@pytest.fixture(scope="module")
def installation(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Lay out the package with the source model in its catalogue, or skip without the engine.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        Maker of folders for the module.

    Returns
    -------
    Path
        The folder to import the package from.
    """
    require_engine()
    return added_models_installation(tmp_path_factory.mktemp("added"))


def _reports(installation: Path, *plans: Plan) -> list[dict[str, Any]]:
    """Run the network of each plan in one interpreter of the installation.

    Parameters
    ----------
    installation : Path
        The folder to import the package from.
    *plans : Plan
        The delay and the runs of each network.

    Returns
    -------
    list[dict[str, Any]]
        The report on each network.
    """
    answer = run_in_installation(installation, PLANS, json.dumps(plans))
    reports: list[dict[str, Any]] = answer["reports"]
    return reports


def _expected(delay: int, steps: int) -> dict[str, Any]:
    """Work out the run without the network: the map, the time of arrival and the leaky membrane.

    A spike of the source at step ``t`` reaches the target at step ``t + 1 + delay``. There a weight
    ``w`` lifts the membrane by ``w * (1 - exp(-1/20))``, and each later step keeps ``exp(-1/20)``
    of it. That is above the threshold of 1 for the weight 30 only, so target 0 fires on every
    arrival and is reset, and the others add up.

    Parameters
    ----------
    delay : int
        Delay of the projection in steps.
    steps : int
        Length of the whole simulation.

    Returns
    -------
    dict[str, Any]
        The spikes of both populations as (step, neuron), and the voltages.
    """
    neuron = CazellesMap()
    fired = [step for step in range(steps) if neuron.step(0.0)]
    arrivals = [step + 1 + delay for step in fired if step + 1 + delay < steps]
    keep = math.exp(-1.0 / 20.0)
    trace = sum(keep ** (steps - 1 - step) for step in arrivals) * (1.0 - keep)
    return {
        "spikes": [
            [[step, neuron] for step in fired for neuron in (0, 1)],
            [[step, 0] for step in arrivals],
        ],
        "source": [neuron.v] * 2,
        "target": [0.0, (WEIGHTS[0, 1] + WEIGHTS[1, 1]) * trace, WEIGHTS[1, 2] * trace],
    }


def _assert_expected(report: dict[str, Any], delay: int, steps: int) -> None:
    """Compare a report with the run worked out by hand.

    Parameters
    ----------
    report : dict[str, Any]
        What the network reported.
    delay : int
        Delay of the projection in steps.
    steps : int
        Length of the whole simulation.
    """
    expected = _expected(delay, steps)
    assert report["spikes"] == expected["spikes"]
    assert report["voltages"] == report["neurons"]
    source, target = report["voltages"]
    assert source == expected["source"]
    # The sum of powers and the step-by-step recurrence round differently.
    np.testing.assert_allclose(target, expected["target"], rtol=1e-12)


@pytest.mark.parametrize("delay", [0, 1, 3])
def test_the_engine_leaves_the_spikes_and_voltages_of_the_python_loop(
    installation: Path, delay: int
) -> None:
    """Every event reaches the monitor of its population with its neuron and its step.

    The source is chaotic from its first return on, so its last voltage is the same on both sides
    only when every step was.

    Parameters
    ----------
    installation : Path
        The package with the source model.
    delay : int
        Delay of the projection in steps.
    """
    backends = ("python", "rust", "auto")
    reports = _reports(installation, *((delay, [(400, backend)]) for backend in backends))
    assert [report.pop("loops") for report in reports] == [["python"], ["native"], ["native"]]
    assert reports[1] == reports[2] == reports[0]
    assert len(reports[0]["spikes"][1]) == 5
    _assert_expected(reports[0], delay, 400)


# The source first fires at step 55. After 56 steps the spike is the last step's, after 57 to 59
# steps it is in the delay of the projection, after 60 it has arrived. In the last case the delay is
# longer than the first run.
@pytest.mark.parametrize(
    ("delay", "first"), [(0, 56), (3, 56), (3, 57), (3, 58), (3, 59), (3, 60), (60, 58)]
)
def test_a_spike_under_way_arrives_in_the_next_run(
    installation: Path, delay: int, first: int
) -> None:
    """Two runs are one longer run, whichever loop did the first.

    Parameters
    ----------
    installation : Path
        The package with the source model.
    delay : int
        Delay of the projection in steps.
    first : int
        Steps of the first run.
    """
    rest = 130 - first
    plans: list[Plan] = [
        (delay, [(130, "python")]),
        (delay, [(first, "rust"), (rest, "python")]),
        (delay, [(first, "auto"), (rest, "auto")]),
    ]
    reports = _reports(installation, *plans)
    loops = [report.pop("loops") for report in reports]
    assert loops == [["python"], ["native", "python"], ["native", "python"]]
    assert reports[1] == reports[2] == reports[0]
    assert len(reports[0]["spikes"][1]) == 1
    _assert_expected(reports[0], delay, 130)


@pytest.mark.parametrize(
    ("first", "reason"),
    [
        (56, "spikes of the previous run's last step still to deliver"),
        (57, "delayed current of the previous run still in flight"),
    ],
)
def test_a_forced_engine_does_not_drop_a_spike_under_way(
    installation: Path, first: int, reason: str
) -> None:
    """The engine starts empty, so a second run in it is refused and the network can still go on.

    Parameters
    ----------
    installation : Path
        The package with the source model.
    first : int
        Steps of the first run.
    reason : str
        What the refusal says is under way.
    """
    runs = [(first, "rust"), (10, "rust"), (130 - first, "python")]
    (report,) = _reports(installation, (3, runs))
    assert report["loops"][::2] == ["native", "python"]
    assert reason in report["loops"][1]
    _assert_expected(report, 3, 130)


def test_the_engine_goes_on_from_the_clock_that_a_network_took_over(installation: Path) -> None:
    """The first spike falls in the last step, 55 after the 40 of the earlier network.

    A run with ``backend="rust"`` is refused where the engine cannot compute it, so its report
    comes from the engine.

    Parameters
    ----------
    installation : Path
        The package with the source model.
    """
    answer = run_in_installation(installation, TAKEN_OVER)
    assert answer["reports"] == [[[95, 95], [0, 1], [1, 1], 96]] * 2
