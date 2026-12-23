# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Steps of the reward learning

"""One step of the reward learning follows its equations for every kind of connectivity."""

from __future__ import annotations

import math

import numpy as np
import pytest

from sc_neurocore import StochasticLIFNeuron
from sc_neurocore.learning.advanced import RewardModulatedLearner
from sc_neurocore.network.network import Network
from sc_neurocore.network.population import Population
from sc_neurocore.network.projection import Projection


def test_the_weights_follow_the_traces_of_a_sparse_projection() -> None:
    """Each synapse takes the product of its own two traces, summed with the decay."""
    source, target = Population(StochasticLIFNeuron, n=6), Population(StochasticLIFNeuron, n=5)
    projection = Projection(source, target, weight=1.0, probability=0.4, seed=5)
    learner = RewardModulatedLearner(Network(source, target, projection), tau_reward=30.0)
    generator = np.random.default_rng(0)
    before, after = np.zeros(6), np.zeros(5)
    eligibility = np.zeros((6, 5))
    for _ in range(8):
        fired, answered = generator.integers(0, 2, 6), generator.integers(0, 2, 5)
        learner.observe_step({source: fired, target: answered})
        before = math.exp(-1 / 20) * before + fired
        after = math.exp(-1 / 20) * after + answered
        eligibility = math.exp(-1 / 30) * eligibility + np.outer(before, after)
    learner.step(0.5)
    assert 0 < projection.n_synapses < 30
    for row in range(6):
        for at in range(projection.indptr[row], projection.indptr[row + 1]):
            expected = 1.0 + 0.01 * 0.5 * eligibility[row, projection.indices[at]]
            assert projection.data[at] == pytest.approx(expected)


def test_a_projection_added_later_learns_from_then_on() -> None:
    """Its eligibility starts with the first step that follows."""
    source, target = Population(StochasticLIFNeuron, n=2), Population(StochasticLIFNeuron, n=2)
    network = Network(source, target)
    learner = RewardModulatedLearner(network)
    learner.observe_step({source: np.ones(2), target: np.ones(2)})
    late = Projection(source, target, weight=0.2)
    network.add(late)
    learner.step(1.0)
    assert np.all(late.data == 0.2)
    learner.observe_step({source: np.ones(2), target: np.ones(2)})
    learner.step(1.0)
    np.testing.assert_allclose(late.data, 0.21)


def test_a_population_outside_the_network_counts_as_silent() -> None:
    """The network feeds such a projection with zeros, and the learner agrees."""
    source, target = Population(StochasticLIFNeuron, n=2), Population(StochasticLIFNeuron, n=2)
    projection = Projection(source, target, weight=0.2)
    learner = RewardModulatedLearner(Network(target, projection))
    learner.observe_step({target: np.ones(2)})
    learner.step(1.0)
    assert np.all(projection.data == 0.2)


@pytest.mark.parametrize(("reward", "error"), [(math.nan, ValueError), (True, TypeError)])
def test_a_reward_that_is_no_number_is_refused(reward: float, error: type[Exception]) -> None:
    """The refused reward leaves the weights alone.

    Parameters
    ----------
    reward : float
        Value given as the reward.
    error : type[Exception]
        Error it raises.
    """
    source, target = Population(StochasticLIFNeuron, n=2), Population(StochasticLIFNeuron, n=2)
    projection = Projection(source, target, weight=0.2)
    learner = RewardModulatedLearner(Network(source, target, projection))
    learner.observe_step({source: np.ones(2), target: np.ones(2)})
    with pytest.raises(error, match="reward"):
        learner.step(reward)
    assert np.all(projection.data == 0.2)
