# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Objects that follow a running network

"""A network hands the spikes of every step to its observers, and only on a backend that can."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pytest

from sc_neurocore import StochasticLIFNeuron
from sc_neurocore.network.monitor import SpikeMonitor
from sc_neurocore.network.network import Network
from sc_neurocore.network.population import Population
from sc_neurocore.network.projection import Projection
from sc_neurocore.network.step_observer import StepObserver
from sc_neurocore.network.stimulus import PoissonInput


class Recorder:
    """Observer that keeps the spikes of every step."""

    def __init__(self) -> None:
        self.steps: list[dict[Population, np.ndarray[Any, Any]]] = []

    def observe_step(self, spikes: Mapping[Population, np.ndarray[Any, Any]]) -> None:
        """Keep the spikes of one step.

        Parameters
        ----------
        spikes : Mapping[Population, np.ndarray[Any, Any]]
            For every population one 0 or 1 per neuron.
        """
        self.steps.append(dict(spikes))


def test_an_observer_sees_the_spikes_the_monitor_records() -> None:
    """Over two runs each step arrives once, with all populations."""
    source, target = Population(StochasticLIFNeuron, n=4), Population(StochasticLIFNeuron, n=3)
    projection = Projection(source, target, weight=5.0, probability=1.0)
    drive = PoissonInput(n=4, rate_hz=300.0, weight=30.0, dt=0.001, seed=2)
    monitor, recorder = SpikeMonitor(target), Recorder()
    network = Network(source, target, projection, drive, monitor, recorder)
    network.run(0.03)
    network.run(0.02)
    assert isinstance(recorder, StepObserver)
    assert [set(step) for step in recorder.steps] == [{source, target}] * 50
    seen = [int(step[target].sum()) for step in recorder.steps]
    recorded = np.bincount(np.asarray(monitor.spike_times, dtype=int), minlength=50)
    assert sum(seen) > 0
    assert seen == recorded.tolist()


@pytest.mark.parametrize(
    ("backend", "refusal"), [("rust", NotImplementedError), ("mpi", ValueError)]
)
def test_a_backend_without_steps_refuses_an_observer(
    backend: str, refusal: type[Exception]
) -> None:
    """The run stops with the reason before a step is lost.

    Parameters
    ----------
    backend : str
        Backend that does not return single steps.
    refusal : type[Exception]
        Error that the backend raises.
    """
    recorder = Recorder()
    network = Network(Population(StochasticLIFNeuron, n=2), recorder)
    with pytest.raises(refusal, match="step observers"):
        network.run(0.01, backend=backend)
    assert recorder.steps == []


def test_an_object_without_the_method_is_still_refused() -> None:
    """The network names the type it does not know."""
    with pytest.raises(TypeError, match="object"):
        Network(object())
