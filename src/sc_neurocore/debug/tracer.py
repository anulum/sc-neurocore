# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Execution trace recorder for spike-level debugging

"""Record full SNN execution trace for post-hoc analysis.

Captures per-neuron per-timestep: voltage, spike, input current.
Enables temporal debugging: find where spikes diverge, trace causal
chains through synaptic connections, compare two runs.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from sc_neurocore.network import Network, Population


@dataclass
class ExecutionTrace:
    """Complete execution trace of an SNN run.

    Attributes
    ----------
    n_neurons : int
        Total neurons across all populations.
    n_steps : int
        Number of simulation timesteps.
    spikes : np.ndarray[Any, Any]
        Shape (n_steps, n_neurons).
        Binary spike matrix.
    voltages : np.ndarray[Any, Any]
        Shape (n_steps, n_neurons).
        Membrane voltages.
    currents : np.ndarray[Any, Any]
        Shape (n_steps, n_neurons).
        Input currents.
    population_labels : list[str], default=field(default_factory=list)
        Population names.
    population_ranges : list[tuple[int, int]], default=field(default_factory=list)
        First neuron of each population, and the one after its last.
    connections : np.ndarray[Any, Any] | None, default=None
        Shape (n_connections, 3).
        Source neuron, target neuron, and steps from a spike to the current it gives.
        ``None`` when they are not known.
    """

    n_neurons: int
    n_steps: int
    spikes: np.ndarray[Any, Any]
    voltages: np.ndarray[Any, Any]
    currents: np.ndarray[Any, Any]
    population_labels: list[str] = field(default_factory=list)
    population_ranges: list[tuple[int, int]] = field(default_factory=list)
    connections: np.ndarray[Any, Any] | None = None

    @property
    def spike_count(self) -> int:
        """Total spikes in the trace."""
        return int(self.spikes.sum())

    @property
    def firing_rates(self) -> np.ndarray[Any, Any]:
        """Per-neuron firing rate (spikes per step)."""
        rates: np.ndarray[Any, Any] = self.spikes.mean(axis=0)
        return rates

    def neuron_trace(self, neuron_id: int) -> dict[str, np.ndarray[Any, Any]]:
        """Extract full trace for one neuron."""
        return {
            "spikes": self.spikes[:, neuron_id],
            "voltages": self.voltages[:, neuron_id],
            "currents": self.currents[:, neuron_id],
            "spike_times": np.where(self.spikes[:, neuron_id] > 0)[0],
        }

    def spike_times(self, neuron_id: int) -> np.ndarray[Any, Any]:
        """Timesteps when a neuron spiked."""
        return np.where(self.spikes[:, neuron_id] > 0)[0]

    def population_spikes(self, pop_label: str) -> np.ndarray[Any, Any]:
        """Spike matrix for one population."""
        for label, (start, end) in zip(self.population_labels, self.population_ranges):
            if label == pop_label:
                return self.spikes[:, start:end]
        raise ValueError(f"Population '{pop_label}' not found")


class _StepRecorder:
    """Keeps what a running network shows of each step."""

    def __init__(self, n_steps: int, ranges: list[tuple[int, int]]) -> None:
        n_neurons = ranges[-1][1] if ranges else 0
        self._ranges = ranges
        self.spikes = np.zeros((n_steps, n_neurons), dtype=np.int8)
        self.voltages = np.zeros((n_steps, n_neurons), dtype=np.float64)
        self.currents = np.zeros((n_steps, n_neurons), dtype=np.float64)
        self._step = 0

    def observe_currents(self, currents: Mapping[Population, np.ndarray[Any, Any]]) -> None:
        """Keep the input of one step."""
        for (start, end), values in zip(self._ranges, currents.values(), strict=True):
            self.currents[self._step, start:end] = values

    def observe_step(self, spikes: Mapping[Population, np.ndarray[Any, Any]]) -> None:
        """Keep the spikes of one step and the voltages after it."""
        for (start, end), (pop, values) in zip(self._ranges, spikes.items(), strict=True):
            self.spikes[self._step, start:end] = values
            self.voltages[self._step, start:end] = pop.voltages
        self._step += 1


class SpikeTracer:
    """Records what every neuron does in a run of a network.

    The network makes the run itself, with its Python backend, and the tracer
    follows it as an observer. A traced run is therefore the run that
    :meth:`~sc_neurocore.network.Network.run` makes: it continues earlier runs,
    fills the monitors, and lets plasticity and other observers work.

    Parameters
    ----------
    network : Network
        The network whose steps are recorded.

    Examples
    --------
    Two runs of identically seeded networks record the same spikes:

    >>> from sc_neurocore.debug.analyzer import find_divergence
    >>> from sc_neurocore.network import Network, PoissonInput, Population
    >>> def build():
    ...     population = Population("LapicqueNeuron", 3, params={"tau": 5.0, "dt": 1.0})
    ...     return Network(population, PoissonInput(n=3, rate_hz=800.0, weight=2.0, seed=7))
    >>> trace = SpikeTracer(build()).run(duration=0.02, dt=0.001)
    >>> trace.spikes.shape
    (20, 3)
    >>> find_divergence(trace, SpikeTracer(build()).run(duration=0.02, dt=0.001)) is None
    True
    """

    def __init__(self, network: Network) -> None:
        self.network = network

    def run(
        self, duration: float, dt: float = 0.001, seed: int = 42, spike_gating: bool = False
    ) -> ExecutionTrace:
        """Run the network and record every step.

        Parameters
        ----------
        duration : float
            Length of the run in seconds.
        dt : float, default=0.001
            Length of a step in seconds, the same as in earlier runs of the network.
        seed : int, default=42
            Seed of NumPy's process-wide generator, for models that draw from it. The
            network's own generator has the seed of the network.
        spike_gating : bool, default=False
            Skip neurons that a step would not change, as in ``Network.run``.

        Returns
        -------
        ExecutionTrace
            Spikes, voltages after the step and input currents, one row for each step
            of this run, and the connections as they are at its end.
        """
        np.random.seed(seed)
        populations = self.network.populations
        ends = list(itertools.accumulate(pop.n for pop in populations))
        ranges = list(zip([0, *ends], ends, strict=False))
        recorder = _StepRecorder(int(round(duration / dt)), ranges)
        others = self.network.observers
        self.network.observers = [*others, recorder]
        try:
            self.network.run(duration, dt=dt, backend="python", spike_gating=spike_gating)
        finally:
            self.network.observers = others
        return ExecutionTrace(
            n_neurons=recorder.spikes.shape[1],
            n_steps=recorder.spikes.shape[0],
            spikes=recorder.spikes,
            voltages=recorder.voltages,
            currents=recorder.currents,
            population_labels=[pop.label for pop in populations],
            population_ranges=ranges,
            connections=self._connections(ranges),
        )

    def _connections(self, ranges: list[tuple[int, int]]) -> np.ndarray[Any, Any]:
        """Return the connections of all projections between the columns of a trace."""
        starts = {
            id(pop): start for pop, (start, _) in zip(self.network.populations, ranges, strict=True)
        }
        rows = [np.zeros((0, 3), dtype=np.int64)]
        for projection in self.network.projections:
            shift = (starts[id(projection.source)], starts[id(projection.target)], 0)
            rows.append(projection.active_connections() + np.array(shift))
        return np.concatenate(rows)
