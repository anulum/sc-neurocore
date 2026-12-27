# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Test of the steps a model takes in one step of the network

"""A population can run its model several times in one step of the network.

A model with a step of 0.1 ms beside one with a step of 1 ms lives in slow
motion. The population then takes ten steps of the first for one of the network.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from sc_neurocore.exceptions import SCHardwareError
from sc_neurocore.network import Network, Population, Projection, SpikeMonitor, StepCurrent
from sc_neurocore.network.export import export_verilog
from sc_neurocore.network.rust_dispatch import population_divergence
from sc_neurocore.neurons.models import PospischilNeuron, SCLapicqueLIFNeuron


@pytest.mark.parametrize("substeps", [1, 3, 10])
def test_a_step_of_the_population_is_that_many_steps_of_the_model(substeps: int) -> None:
    """Voltage and spikes are those of a neuron that is stepped by hand."""
    population = Population(PospischilNeuron, 1, substeps=substeps)
    neuron = PospischilNeuron()
    fired = 0
    for _ in range(600 // substeps):
        spikes = population.step_all(np.array([6.0]))
        by_hand = [neuron.step(6.0) for _ in range(substeps)]
        assert spikes[0] == int(any(by_hand))
        assert population.voltages[0] == neuron.v
        fired += int(spikes[0])
    assert fired > 0


def test_every_neuron_takes_the_same_number_of_steps() -> None:
    """Neurons with different currents each stay with their own hand-stepped neuron."""
    currents = np.array([0.0, 2.0, 8.0])
    population = Population(PospischilNeuron, 3, substeps=4)
    neurons = [PospischilNeuron() for _ in currents]
    for _ in range(100):
        population.step_all(currents)
        for neuron, current in zip(neurons, currents, strict=True):
            for _ in range(4):
                neuron.step(float(current))
    assert population.voltages.tolist() == [neuron.v for neuron in neurons]


def test_two_spikes_in_one_step_of_the_network_count_once() -> None:
    """With a strong current the model fires in every substep, the population once a step."""
    population = Population(SCLapicqueLIFNeuron, 2, substeps=5)
    assert population.step_all(np.array([1000.0, 0.0])).tolist() == [1, 0]


def test_a_network_runs_two_models_on_one_clock() -> None:
    """The delay of a projection counts steps of the network and not of the model."""
    source = Population(SCLapicqueLIFNeuron, 1, label="source")
    target = Population(PospischilNeuron, 1, label="target", substeps=10)
    kick = StepCurrent(onset=0, offset=1, amplitude=1000.0)
    kick.target = source
    network = Network(
        source,
        target,
        Projection(source, target, weight=40.0, delay=3),
        kick,
        SpikeMonitor(source),
        SpikeMonitor(target),
    )
    network.run(0.02, dt=0.001, backend="python")
    by_hand = PospischilNeuron()
    steps = [
        any([by_hand.step(40.0 if step == 4 else 0.0) for _ in range(10)]) for step in range(20)
    ]
    assert network.spike_monitors[0].spike_times.tolist() == [0]
    assert network.spike_monitors[1].spike_times.tolist() == np.flatnonzero(steps).tolist()
    assert any(steps)


def test_spike_gating_changes_nothing() -> None:
    """A run that skips resting neurons gives the spikes of the run that steps them all."""
    trains = []
    for gating in (False, True):
        population = Population("SCLapicqueLIFNeuron", 4, substeps=3)
        kick = StepCurrent(onset=20, offset=60, amplitude=3.0)
        kick.target = population
        monitor = SpikeMonitor(population)
        network = Network(population, kick, monitor)
        network.run(0.1, backend="python", spike_gating=gating)
        trains.append(monitor.spike_times.tolist())
    assert trains[0] == trains[1]
    assert trains[0]


@pytest.mark.parametrize("substeps", [0, -1])
def test_less_than_one_step_is_refused(substeps: int) -> None:
    """A population that never steps its model is refused when it is built."""
    with pytest.raises(ValueError, match="substeps must be at least 1"):
        Population(PospischilNeuron, 1, substeps=substeps)


def test_half_a_step_is_refused() -> None:
    """The number of steps is a whole one."""
    half: Any = 1.5
    with pytest.raises(TypeError):
        Population(PospischilNeuron, 1, substeps=half)


def test_the_native_runner_is_not_used() -> None:
    """The runner takes one step of the model, so a request for it is refused by name."""
    population = Population("SCLapicqueLIFNeuron", 2, label="slow", substeps=2)
    assert "'slow' takes 2 steps of its model" in population_divergence(population)
    with pytest.raises(NotImplementedError, match="'slow' takes 2 steps of its model"):
        Network(population).run(0.01, backend="rust")


def test_a_circuit_is_not_exported(tmp_path: Path) -> None:
    """The exported circuit takes one step of the model in a clock cycle."""
    network = Network(Population("SCLapicqueLIFNeuron", 2, label="slow", substeps=2))
    with pytest.raises(SCHardwareError, match="'slow' takes 2 steps of its model"):
        export_verilog(network, str(tmp_path))
    assert list(tmp_path.iterdir()) == []


def test_a_torch_module_is_refused() -> None:
    """The module takes one step of the model in a step of the network."""
    pytest.importorskip("torch")
    source = Population("SCLapicqueLIFNeuron", 2, label="slow", substeps=2)
    target = Population("SCLapicqueLIFNeuron", 1)
    network = Network(source, target, Projection(source, target, weight=1.0))
    with pytest.raises(NotImplementedError, match="'slow' takes 2"):
        network.to_torch()
