# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Test of the rates in the ready networks

"""No population of a ready network is silent and none fires in every step.

A network that is silent or saturated shows nothing of its structure. The
neurons of one network also have to live on one clock: their models take steps
of different lengths, and a population takes as many as make 1 ms.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from sc_neurocore.model_zoo import (
    auditory_processing,
    brunel_balanced_network,
    central_pattern_generator,
    cortical_column,
    decision_making_circuit,
    dvs_gesture_classifier,
    mnist_classifier,
    shd_speech_classifier,
    visual_cortex_v1,
    working_memory_circuit,
)
from sc_neurocore.network import Network, SpikeMonitor
from sc_neurocore.neurons.models import (
    CompteWMNeuron,
    GolombFSNeuron,
    HodgkinHuxleyNeuron,
    PospischilNeuron,
    WangBuzsakiNeuron,
)

BUILDERS: list[Callable[[], Network]] = [
    auditory_processing,
    brunel_balanced_network,
    central_pattern_generator,
    cortical_column,
    decision_making_circuit,
    dvs_gesture_classifier,
    mnist_classifier,
    shd_speech_classifier,
    visual_cortex_v1,
    working_memory_circuit,
]
SECONDS = 0.2
INNER_STEPS: dict[type[Any], Callable[[float], int]] = {
    HodgkinHuxleyNeuron: lambda dt: round(1.0 / dt),
    WangBuzsakiNeuron: lambda dt: int(0.5 / dt),
    PospischilNeuron: lambda dt: 4,
    GolombFSNeuron: lambda dt: 10,
    CompteWMNeuron: lambda dt: 1,
}
"""How often a model advances its equations by its `dt` in one step."""


def rates(network: Network) -> dict[str, float]:
    """Run a network and return the rate of each population in spikes per second."""
    monitors = {population.label: SpikeMonitor(population) for population in network.populations}
    for monitor in monitors.values():
        network.add(monitor)
    network.run(SECONDS, dt=0.001, backend="python")
    return {
        label: monitor.count / monitor.population.n / SECONDS for label, monitor in monitors.items()
    }


@pytest.mark.parametrize("build", BUILDERS, ids=lambda build: build.__name__)
def test_every_population_fires_and_none_all_the_time(build: Callable[[], Network]) -> None:
    """Each rate lies between 2 and 150 spikes per second."""
    measured = rates(build())
    assert {label: rate for label, rate in measured.items() if not 2.0 < rate < 150.0} == {}


@pytest.mark.parametrize("build", [mnist_classifier, shd_speech_classifier, dvs_gesture_classifier])
def test_the_classifiers_are_silent_without_input(build: Callable[..., Network]) -> None:
    """Turning off the Poisson drive silences even the recurrent speech network."""
    measured = rates(build(input_rate_hz=0.0))
    assert len(measured) == 3
    assert max(measured.values()) == 0.0


@pytest.mark.parametrize(
    "build",
    [
        auditory_processing,
        cortical_column,
        decision_making_circuit,
        visual_cortex_v1,
        working_memory_circuit,
    ],
    ids=lambda build: build.__name__,
)
def test_a_step_of_the_network_is_one_millisecond_for_every_neuron(
    build: Callable[[], Network],
) -> None:
    """The steps of a model, as many as the population takes, make 1 ms."""
    for population in build().populations:
        neuron: Any = population.neurons[0]
        inner_steps = INNER_STEPS[type(neuron)](neuron.dt)
        assert population.substeps * inner_steps * neuron.dt == pytest.approx(1.0)
