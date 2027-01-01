# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestSpikeTracer from former test_debug_toolkit.py

"""A traced run is the run that the network makes."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pytest

from sc_neurocore.debug.tracer import SpikeTracer
from sc_neurocore.network import (
    Network,
    PoissonInput,
    Population,
    Projection,
    SpikeMonitor,
    StateMonitor,
)


def _network() -> Network:
    """Two populations with a delayed projection that learns, its drive and its monitors."""
    source = Population("LapicqueNeuron", 4, params={"tau": 5.0, "dt": 1.0}, label="source")
    target = Population("LapicqueNeuron", 3, params={"tau": 9.0, "dt": 1.0}, label="target")
    projection = Projection(
        source, target, weight=4.0, probability=0.8, delay=2.0, plasticity="stdp", seed=5
    )
    return Network(
        source,
        target,
        projection,
        PoissonInput(n=4, rate_hz=500.0, weight=6.0, seed=7),
        SpikeMonitor(target),
        StateMonitor(target, ["v"]),
    )


def test_a_trace_holds_every_neuron_at_every_step() -> None:
    """Populations follow each other in the columns, and the steps in the rows."""
    trace = SpikeTracer(_network()).run(duration=0.03, dt=0.001)
    assert (trace.n_neurons, trace.n_steps) == (7, 30)
    assert trace.spikes.shape == trace.voltages.shape == trace.currents.shape == (30, 7)
    assert trace.population_labels == ["source", "target"]
    assert trace.population_ranges == [(0, 4), (4, 7)]
    assert trace.population_spikes("source").any()
    assert trace.population_spikes("target").any()


@pytest.mark.parametrize("spike_gating", [False, True])
def test_traced_runs_are_the_runs_of_the_network(spike_gating: bool) -> None:
    """Two traced runs leave monitors, weights, voltages and clock as two plain runs do."""
    traced, plain = _network(), _network()
    tracer = SpikeTracer(traced)
    parts = [tracer.run(duration=0.02, dt=0.001, spike_gating=spike_gating) for _ in range(2)]
    for _ in range(2):
        plain.run(0.02, dt=0.001, backend="python", spike_gating=spike_gating)

    assert traced.elapsed_steps == plain.elapsed_steps == 40
    events, expected = (net.spike_monitors[0].raster_data() for net in (traced, plain))
    assert len(expected[0]) > 0
    np.testing.assert_array_equal(events, expected)
    np.testing.assert_array_equal(traced.projections[0].data, plain.projections[0].data)
    for ours, theirs in zip(traced.populations, plain.populations, strict=True):
        np.testing.assert_array_equal(ours.voltages, theirs.voltages)
    voltages = np.concatenate([part.voltages[:, 4:] for part in parts])
    np.testing.assert_array_equal(voltages, plain.state_monitors[0].traces["v"])


def test_currents_are_those_the_neurons_took() -> None:
    """A second network that gets the recorded input does what the first one did."""
    trace = SpikeTracer(_network()).run(duration=0.03, dt=0.001)
    alone = Population("LapicqueNeuron", 3, params={"tau": 9.0, "dt": 1.0})
    spikes = np.array([alone.step_all(row) for row in trace.currents[:, 4:]])
    np.testing.assert_array_equal(spikes, trace.population_spikes("target"))


class _Counter:
    """An observer that counts steps and can stop a run."""

    def __init__(self, last: int) -> None:
        self.last = last
        self.steps = 0

    def observe_step(self, spikes: Mapping[Population, np.ndarray[Any, Any]]) -> None:
        """Count one step."""
        self.steps += 1
        if self.steps == self.last:
            raise RuntimeError("stopped by an observer")


def test_other_observers_work_and_stay() -> None:
    """A rule that follows the network sees the traced steps; the tracer leaves no trace."""
    network, counter = _network(), _Counter(last=8)
    network.add(counter)
    SpikeTracer(network).run(duration=0.005, dt=0.001)
    assert counter.steps == 5
    with pytest.raises(RuntimeError, match="stopped by an observer"):
        SpikeTracer(network).run(duration=0.005, dt=0.001)
    assert network.observers == [counter]


def test_a_network_without_neurons_has_an_empty_trace() -> None:
    """Nothing to record is no error."""
    trace = SpikeTracer(Network()).run(duration=0.003, dt=0.001)
    assert trace.spikes.shape == (3, 0)
    assert trace.population_ranges == []
