# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Reward learning in a running network

"""A reward changes the synapses that were active in the steps before it."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore import StochasticLIFNeuron
from sc_neurocore.learning.advanced import RewardModulatedLearner
from sc_neurocore.network.monitor import SpikeMonitor
from sc_neurocore.network.network import Network
from sc_neurocore.network.population import Population
from sc_neurocore.network.projection import Projection
from sc_neurocore.network.stimulus import PoissonInput


def _network(weight: float) -> tuple[Network, Population, Projection, SpikeMonitor]:
    """Build twenty driven neurons that project onto ten others.

    Parameters
    ----------
    weight : float
        Weight of every synapse.

    Returns
    -------
    tuple[Network, Population, Projection, SpikeMonitor]
        The network, the target population, the projection and the monitor of the target.
    """
    source = Population(StochasticLIFNeuron, n=20, label="source")
    target = Population(StochasticLIFNeuron, n=10, label="target")
    projection = Projection(source, target, weight=weight, probability=1.0, seed=3)
    drive = PoissonInput(n=20, rate_hz=200.0, weight=30.0, dt=0.001, seed=9)
    monitor = SpikeMonitor(target)
    return Network(source, target, projection, drive, monitor), target, projection, monitor


def test_a_reward_strengthens_and_a_punishment_undoes_it() -> None:
    """The activity of a whole run counts, and equal rewards of both signs cancel."""
    network, _, projection, monitor = _network(2.0)
    learner = RewardModulatedLearner(network)
    network.run(0.05)
    assert monitor.count > 0
    assert np.all(projection.data == 2.0)
    learner.step(0.01)
    assert np.all(projection.data > 2.0)
    learner.step(-0.01)
    np.testing.assert_allclose(projection.data, 2.0)
    learner.step(-1000.0)
    assert np.all(projection.data == 0.0)


def test_synapses_of_silent_neurons_do_not_change() -> None:
    """Only a synapse whose two neurons fired becomes eligible."""
    network, _, projection, _ = _network(2.0)
    learner = RewardModulatedLearner(network)
    network.stimuli.clear()
    network.run(0.05)
    learner.step(1.0)
    assert np.all(projection.data == 2.0)


def test_the_eligibility_fades_until_the_reward_comes() -> None:
    """A late reward changes the weights less than one that follows at once."""
    changes = []
    for pause in (0, 200):
        network, target, projection, _ = _network(2.0)
        learner = RewardModulatedLearner(network, tau_reward=50.0)
        network.run(0.05)
        silent = {member: np.zeros(member.n) for member in network.populations}
        for _ in range(pause):
            learner.observe_step(silent)
        learner.step(0.01)
        changes.append(float(np.mean(projection.data - 2.0)))
    assert 0.0 < changes[1] < 0.1 * changes[0]


def test_a_reward_before_any_step_changes_nothing() -> None:
    """Without activity nothing is eligible."""
    network, _, projection, _ = _network(2.0)
    RewardModulatedLearner(network).step(1.0)
    assert np.all(projection.data == 2.0)


@pytest.mark.parametrize("tau", [0.0, -5.0])
def test_a_decay_that_is_not_positive_is_refused(tau: float) -> None:
    """The refused learner has not joined the network.

    Parameters
    ----------
    tau : float
        Decay in steps.
    """
    network, _, _, _ = _network(2.0)
    with pytest.raises(ValueError, match="tau_reward"):
        RewardModulatedLearner(network, tau_reward=tau)
    assert network.observers == []
