# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestCausalChain from former test_debug_toolkit.py

"""Focused suite: TestCausalChain from former test_debug_toolkit.py."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sc_neurocore.debug.analyzer import (
    causal_chain,
    CausalEvent,
)
from sc_neurocore.debug.tracer import SpikeTracer
from sc_neurocore.network import Network, PoissonInput, Population, Projection
from tests.debug_toolkit_support import (
    _make_trace,
)


class TestCausalChain:
    """Tracing the causal chain of a spike."""

    def test_single_spike(self) -> None:
        """A lone spike gives a chain that starts at its step."""
        spikes = np.zeros((10, 5), dtype=np.int8)
        spikes[5, 2] = 1
        currents = np.random.randn(10, 5) * 0.01
        voltages = np.random.randn(10, 5) * 0.1
        trace = _make_trace(spikes=spikes, currents=currents, voltages=voltages)
        chain = causal_chain(trace, neuron_id=2, timestep=5, max_depth=3)
        assert len(chain) >= 1
        assert isinstance(chain[0], CausalEvent)
        assert chain[0].timestep == 5
        assert chain[0].neuron_id == 2
        assert chain[0].spiked is True

    def test_causal_chain_with_predecessors(self) -> None:
        """A spike with two predecessors gives at least three events."""
        spikes = np.zeros((10, 5), dtype=np.int8)
        spikes[5, 2] = 1
        spikes[4, 0] = 1
        spikes[4, 1] = 1
        currents = np.ones((10, 5)) * 0.1
        voltages = np.ones((10, 5)) * 0.5
        trace = _make_trace(spikes=spikes, currents=currents, voltages=voltages)
        chain = causal_chain(trace, neuron_id=2, timestep=5, max_depth=5)
        assert len(chain) >= 3  # target + 2 predecessors

    def test_max_depth_respected(self) -> None:
        """The chain stops at its maximum depth."""
        spikes = np.ones((10, 5), dtype=np.int8)
        trace = _make_trace(spikes=spikes)
        chain = causal_chain(trace, neuron_id=0, timestep=9, max_depth=2)
        timesteps_in_chain = {e.timestep for e in chain}
        assert min(timesteps_in_chain) >= 7

    def test_early_stop_at_time_zero(self) -> None:
        """A spike at step 0 has no predecessor."""
        spikes = np.zeros((10, 5), dtype=np.int8)
        spikes[0, 0] = 1
        trace = _make_trace(spikes=spikes)
        chain = causal_chain(trace, neuron_id=0, timestep=0, max_depth=5)
        assert len(chain) == 1


class TestConnectedChain:
    """Chains that follow the connections of a traced network."""

    def test_only_spikes_that_reach_the_neuron_are_listed(self) -> None:
        """Neuron 0 drives 1, 1 drives 2 after two more steps, 3 drives nobody."""
        spikes = np.zeros((10, 4), dtype=np.int8)
        spikes[9, 2] = 1  # to explain
        spikes[7, 1] = 1  # arrives at step 10, too late
        spikes[6, 1] = 1  # arrives at step 9
        spikes[5, 0] = 1  # reaches neuron 1 at step 6
        spikes[6, 0] = 1  # reaches neuron 1 after its spike that counts
        spikes[2, 1] = 1  # earlier input that the membrane may remember
        spikes[3:9, 3] = 1
        trace = _make_trace(n_neurons=4, spikes=spikes)
        trace.connections = np.array([[0, 1, 1], [1, 2, 3]])
        chain = causal_chain(trace, neuron_id=2, timestep=9, max_depth=9)
        found = [(event.timestep, event.neuron_id) for event in chain]
        assert found == [(9, 2), (6, 1), (5, 0), (2, 1)]

    def test_a_neuron_without_input_has_no_causes(self) -> None:
        """Nothing in the network reached it."""
        trace = _make_trace(spikes=np.ones((10, 5), dtype=np.int8))
        trace.connections = np.array([[0, 1, 1]])
        assert len(causal_chain(trace, neuron_id=3, timestep=9)) == 1

    @pytest.mark.parametrize("delay", [0.0, 3.0, np.array([0.0, 4.0, 2.0, 0.0])])
    def test_a_traced_chain_explains_the_current(self, delay: float | np.ndarray[Any, Any]) -> None:
        """Spikes that arrive at a step give its whole current, whatever the delay."""
        source = Population("LapicqueNeuron", 2, params={"tau": 5.0, "dt": 1.0})
        target = Population("LapicqueNeuron", 2, params={"tau": 9.0, "dt": 1.0})
        projection = Projection(source, target, weight=4.0, probability=1.0, delay=delay)
        projection.data = np.array([4.0, 3.0, 0.0, 5.0])
        drive = PoissonInput(n=2, rate_hz=400.0, weight=6.0, seed=7)
        trace = SpikeTracer(Network(source, target, projection, drive)).run(duration=0.04)
        assert trace.connections is not None
        assert trace.connections[:, :2].tolist() == [[0, 2], [0, 3], [1, 3]]
        weight = {(0, 2): 4.0, (0, 3): 3.0, (1, 3): 5.0}
        expected = np.zeros_like(trace.currents[:, 2:])
        for pre, post, steps in trace.connections.tolist():
            expected[steps:, post - 2] += weight[pre, post] * trace.spikes[:-steps, pre]
        np.testing.assert_allclose(trace.currents[:, 2:], expected)
        assert expected.any()
