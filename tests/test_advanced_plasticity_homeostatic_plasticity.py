# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Homeostatic scaling in a running network

"""Homeostatic scaling brings a running population to its target rate from any weight."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore import StochasticLIFNeuron
from sc_neurocore.learning.advanced import HomeostaticPlasticity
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


@pytest.mark.parametrize("weight", [0.002, 0.5, 2.0])
def test_a_population_settles_at_its_target_rate(weight: float) -> None:
    """Too weak and too strong synapses are both scaled until the rate is right.

    Parameters
    ----------
    weight : float
        Weight of every synapse at the start.
    """
    network, target, projection, monitor = _network(weight)
    rule = HomeostaticPlasticity(target_rate=20.0, tau=500.0)
    rule.attach(network, target)
    network.run(6.0)
    late = np.asarray(monitor.spike_times) >= 4000
    assert late.sum() / target.n / 2.0 == pytest.approx(20.0, rel=0.2)
    assert rule.rate == pytest.approx(20.0, rel=0.5)
    assert (projection.data[0] > weight) == (weight == 0.002)


def test_without_the_rule_the_rate_stays_off_target() -> None:
    """The same network fires far above the target when nothing scales it."""
    network, target, projection, monitor = _network(0.5)
    network.run(1.0)
    assert monitor.count / target.n > 200
    assert np.all(projection.data == 0.5)


def test_only_projections_onto_the_population_are_scaled() -> None:
    """A projection in the other direction keeps its weights."""
    network, target, projection, _ = _network(0.5)
    back = Projection(target, projection.source, weight=0.25, probability=1.0, seed=4)
    network.add(back)
    HomeostaticPlasticity(target_rate=20.0, tau=100.0).attach(network, target)
    network.run(0.05)
    assert np.all(projection.data < 0.5)
    assert np.all(back.data == 0.25)


def test_a_rule_follows_one_population_of_the_network() -> None:
    """A foreign population, a second one and a missing one are refused."""
    network, target, projection, _ = _network(0.5)
    rule = HomeostaticPlasticity()
    with pytest.raises(RuntimeError, match="attach a population"):
        rule.observe_step({target: np.zeros(target.n)})
    with pytest.raises(ValueError, match="does not belong"):
        rule.attach(network, Population(StochasticLIFNeuron, n=1))
    assert network.observers == []
    rule.attach(network, target)
    with pytest.raises(ValueError, match="follows one population"):
        rule.attach(network, projection.source)
    assert network.observers == [rule]
