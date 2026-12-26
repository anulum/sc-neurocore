# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — networks that the tests of the MPI backend run on every rank

"""Networks that the tests of the MPI backend run on every rank.

``mpirun -n RANKS python network_ranks.py CASE FOLDER`` builds the same network
on every rank, runs it and writes what the rank then holds to
``FOLDER/rank_<rank>.json``. The tests compare these records.
"""

from __future__ import annotations

import json
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from mpi4py import MPI

from sc_neurocore.network import Network, Population, Projection, RateMonitor, SpikeMonitor
from sc_neurocore.neurons.equation_builder import EquationNeuron
from sc_neurocore.neurons.stochastic_lif import StochasticLIFNeuron

RANK: int = MPI.COMM_WORLD.Get_rank()


class CountingNeuron:
    """Add up its input and spike at the threshold.

    ``v`` is the sum since the last spike, ``steps`` counts the steps, ``received``
    is the current of the last one and ``stepped_by`` the rank that took it, -1
    before the first.

    Parameters
    ----------
    bias : float, default=0.25
        What the neuron adds in every step.
    """

    def __init__(self, bias: float = 0.25) -> None:
        self.bias = bias
        self.v = 0.0
        self.stepped_by = -1
        self.steps = 0
        self.received = 0.0

    def step(self, current: float) -> int:
        """Add the bias and the current and return whether the neuron spiked."""
        self.stepped_by = RANK
        self.steps += 1
        self.received = float(current)
        self.v += self.bias + current
        if self.v < 1.0:
            return 0
        self.v = 0.0
        return 1


class FailingNeuron(CountingNeuron):
    """Refuse the third step."""

    def step(self, current: float) -> int:
        """Advance like the other neurons until the third step."""
        if self.steps == 2:
            raise ArithmeticError("this neuron takes two steps only")
        return super().step(current)


class DrawingNeuron(CountingNeuron):
    """Draw its input from the process-wide NumPy generator."""

    def step(self, current: float) -> int:
        """Keep the draw as the state of the neuron."""
        self.v = float(np.random.random())
        return 0


class LockedNeuron(CountingNeuron):
    """Hold a lock, which exists in one process only."""

    def __init__(self) -> None:
        super().__init__()
        self.lock = threading.Lock()


class LockingNeuron(CountingNeuron):
    """Take a lock while it is stepped."""

    def step(self, current: float) -> int:
        """Advance like the other neurons and keep a new lock."""
        self.lock = threading.Lock()
        return super().step(current)


class FailingMonitor(SpikeMonitor):
    """Refuse to record one step, the third or another one.

    Attributes
    ----------
    last : int, default=2
        The step that is refused.
    """

    last: int = 2

    def record(self, spikes: np.ndarray[Any, Any], t_step: int) -> None:
        """Record like the other monitors until that step."""
        if t_step == self.last:
            raise OSError("this monitor is full")
        super().record(spikes, t_step)


def chain() -> Network:
    """Return three noisy populations joined by projections with every kind of delay."""
    first, second, third = (
        Population(
            StochasticLIFNeuron,
            n,
            params={"v_rest": rest, "noise_std": 0.05, "tau_mem": 5.0, "seed": 7},
            label=label,
        )
        for n, rest, label in ((6, 1.3, "first"), (5, 0.0, "second"), (4, 0.0, "third"))
    )
    every = np.ones((5, 4)).nonzero()
    pointers = np.arange(0, 21, 4)
    weights = np.linspace(0.3, 0.9, 20)
    return Network(
        first,
        second,
        third,
        Projection(first, second, weight=0.37, probability=0.8, seed=1, delay=3.0),
        Projection(
            second,
            third,
            weight=0.9,
            topology=(pointers, every[1], weights),
            delay=np.arange(20) % 4,
        ),
        Projection(first, third, weight=0.41, probability=0.7, seed=3),
        Projection(third, first, weight=-0.2, probability=0.5, seed=4),
        *(SpikeMonitor(population) for population in (first, second, third)),
        RateMonitor(third),
        seed=5,
    )


def equations() -> Network:
    """Return two populations of equation neurons, which hold compiled functions."""
    parameters: dict[str, Any] = {
        "equations": {"v": "(drive - v) / tau + I"},
        "threshold": "v > 0.4",
        "reset": {"v": "0"},
        "parameters": {"tau": 5.0, "drive": 0.7},
        "state": {"v": 0.3},
        "dt": 1.0,
    }
    first = Population(EquationNeuron, 3, params=parameters, label="first")
    second = Population(EquationNeuron, 2, params=parameters, label="second")
    return Network(
        first,
        second,
        Projection(first, second, weight=0.5),
        Projection(second, first, weight=0.7, delay=2.0),
        SpikeMonitor(first),
        SpikeMonitor(second),
    )


def engine() -> Network:
    """Return a population that the native engine steps and one that drives it."""
    first = Population(CountingNeuron, 4)
    second = Population("SCLapicqueLIFNeuron", 3)
    return Network(
        first,
        second,
        Projection(first, second, weight=5.0),
        SpikeMonitor(first),
        SpikeMonitor(second),
    )


def described(network: Network) -> dict[str, Any]:
    """Return everything a rank holds of a network after a run."""
    return {
        "voltages": [population.voltages.tolist() for population in network.populations],
        "states": [
            [neuron_state(neuron) for neuron in population.neurons]
            for population in network.populations
        ],
        "in_flight": [projection.has_pending for projection in network.projections],
        "spikes": [
            [axis.tolist() for axis in monitor.raster_data()] for monitor in network.spike_monitors
        ],
        "rates": [monitor.rate.tolist() for monitor in network.rate_monitors],
    }


def neuron_state(neuron: Any) -> dict[str, str]:
    """Return the numbers a neuron holds, but not which rank stepped it."""
    names = getattr(type(neuron), "__slots__", None) or vars(neuron)
    values = {name: getattr(neuron, name) for name in names if name != "stepped_by"}
    values |= values.get("state", {})
    return {
        name: repr(value)
        for name, value in values.items()
        if isinstance(value, (int, float, np.ndarray))
    }


def compared(build: Callable[[], Network], *runs: tuple[int, str]) -> dict[str, Any]:
    """Run a network in parts on the named backends and once more in Python alone."""
    network, reference = build(), build()
    for steps, backend in runs:
        network.run(steps * 0.001, backend=backend)
        reference.run(steps * 0.001, backend="python")
    return {"network": described(network), "reference": described(reference)}


def refusal(network: Network, **settings: Any) -> dict[str, Any]:
    """Run a network that cannot finish and return the error and what the run left."""
    try:
        network.run(0.01, backend="mpi", **settings)
    except Exception as error:
        cause = error.__cause__
        return {
            "error": [type(error).__name__, str(error)],
            "cause": cause and [type(cause).__name__, str(cause)],
            "steps": [[n.steps for n in pop.neurons] for pop in network.populations],
        }
    return {"error": None}


def watched_until(step: int) -> Network:
    """Return a network whose monitor refuses to record a step."""
    watched = Population(CountingNeuron, 2)
    monitor = FailingMonitor(watched)
    monitor.last = step
    return Network(watched, Population(CountingNeuron, 2), monitor)


def unregistered() -> Network:
    """Return a network whose projections leave it and enter it from outside."""
    inside = Population(CountingNeuron, 3)
    outside = Population(CountingNeuron, 2)
    return Network(
        inside,
        Population(CountingNeuron, 2),
        Projection(inside, outside, weight=1.0, delay=2.0),
        Projection(outside, inside, weight=1.0),
        SpikeMonitor(inside),
        SpikeMonitor(outside),
    )


def three_inputs() -> Network:
    """Return a network where the order of the sum of the currents decides the last bit."""
    first, second, target = (Population(CountingNeuron, 1, params={"bias": 1.0}) for _ in range(3))
    return Network(
        first,
        second,
        target,
        Projection(second, target, weight=0.1),
        Projection(first, target, weight=0.2),
        Projection(target, target, weight=0.3),
    )


def draws(seed: int, *runs: int) -> dict[str, Any]:
    """Return the draws of a population on every rank and what the caller draws next."""
    network = Network(
        *(Population(DrawingNeuron, 2) for _ in range(MPI.COMM_WORLD.Get_size())), seed=seed
    )
    np.random.seed(11)
    drawn = []
    for steps in runs:
        network.run(steps * 0.001, backend="mpi")
        drawn.append([population.voltages.tolist() for population in network.populations])
    return {"drawn": drawn, "next": float(np.random.random())}


CASES: dict[str, Callable[[], Any]] = {
    "chain": lambda: compared(chain, (200, "mpi")),
    "chain-in-parts": lambda: compared(chain, (70, "mpi"), (60, "mpi"), (70, "python")),
    "equations": lambda: compared(equations, (40, "mpi"), (20, "python")),
    "engine": lambda: compared(engine, (40, "mpi"), (20, "python")),
    "unregistered": lambda: compared(unregistered, (9, "mpi")),
    "three-inputs": lambda: compared(three_inputs, (2, "mpi")),
    "owners": lambda: [
        [population.neurons[0].stepped_by for population in network.populations]
        for network in [Network(*(Population(CountingNeuron, 1) for _ in range(5)))]
        if network.run(0.002, backend="mpi") is None
    ],
    "failing-neuron": lambda: refusal(
        Network(Population(CountingNeuron, 2), Population(FailingNeuron, 2))
    ),
    "failing-monitor": lambda: refusal(watched_until(2)),
    "failing-last-monitor": lambda: refusal(watched_until(9)),
    "locked-neuron": lambda: refusal(
        Network(Population(CountingNeuron, 2), Population(LockedNeuron, 2, label="locked"))
    ),
    "locking-neuron": lambda: refusal(
        Network(Population(CountingNeuron, 2), Population(LockingNeuron, 2, label="locked"))
    ),
    "draws-once": lambda: draws(5, 6),
    "draws-twice": lambda: draws(5, 2, 4),
    "draws-of-the-last-seed": lambda: draws(2**32 - 1, 1),
    "draws-of-a-large-seed": lambda: draws(2**40, 1),
}


if __name__ == "__main__":
    case, folder = sys.argv[1:]
    record = CASES[case]()
    (Path(folder) / f"rank_{RANK}.json").write_text(json.dumps(record))
