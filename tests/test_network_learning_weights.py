# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of weights that change while a network runs

"""Test which connections of a network grow and shrink while it runs."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.network import Network, Population, Projection, StepCurrent, TimedArray

DECAY = np.exp(-1.0 / 20.0)


def cells(n: int) -> Population:
    """Give leaky neurons that fire in the step of a strong pulse and rest otherwise."""
    return Population("SCLapicqueLIFNeuron", n=n)


def pulse(target: Population, step: int) -> StepCurrent:
    """Give a pulse that makes every neuron of the target fire once in the given step."""
    current = StepCurrent(onset=step, offset=step + 1, amplitude=30.0)
    current.target = target
    return current


def weight_after(first: int, second: int, weight: float) -> float:
    """Let the source and the target fire once each and return the weight between them."""
    source, target = cells(1), cells(1)
    synapse = Projection(source, target, weight, topology="all_to_all", plasticity="stdp")
    Network(source, target, synapse, pulse(source, first), pulse(target, second)).run(0.08)
    return float(synapse.data[0])


@pytest.mark.parametrize("sign", [1.0, -1.0], ids=["excitatory", "inhibitory"])
def test_the_strength_follows_the_order_of_the_spikes(sign: float) -> None:
    """A source spike five steps before the target strengthens, one five steps after it weakens."""
    assert weight_after(20, 25, 0.5 * sign) == pytest.approx(sign * (0.5 + 0.01 * DECAY**5))
    assert weight_after(25, 20, 0.5 * sign) == pytest.approx(sign * (0.5 - 0.012 * DECAY**5))


@pytest.mark.parametrize("sign", [1.0, -1.0], ids=["excitatory", "inhibitory"])
def test_a_connection_without_strength_comes_back_with_its_sign(sign: float) -> None:
    """The strength stops at zero, and later pairs of spikes let it grow again."""
    synapse = Projection(cells(1), cells(1), 0.001 * sign, topology="all_to_all", plasticity="stdp")
    spike, rest = np.ones(1), np.zeros(1)
    synapse.update_plasticity(rest, spike)
    synapse.update_plasticity(spike, rest)
    assert synapse.data[0] == 0.0
    assert not np.any(synapse.propagate(spike))
    for _ in range(60):
        synapse.update_plasticity(rest, rest)
    synapse.update_plasticity(spike, rest)
    synapse.update_plasticity(rest, spike)
    left = 0.012 * DECAY**62  # what the first target spike still takes away
    assert synapse.data[0] == pytest.approx(sign * 0.01 * DECAY, abs=left)


def test_every_connection_learns_from_its_own_two_neurons() -> None:
    """A sparse projection equals the rule written out for each connection."""
    rng = np.random.default_rng(3)
    source, target = cells(7), cells(5)
    synapses = Projection(source, target, weight=0.05, probability=0.5, plasticity="stdp", seed=4)
    pairs = [
        (i, int(j))
        for i in range(7)
        for j in synapses.indices[synapses.indptr[i] : synapses.indptr[i + 1]]
    ]
    expected = synapses.data.copy()
    before, after = np.zeros(7), np.zeros(5)
    for _ in range(100):
        fired, answered = rng.random(7) < 0.2, rng.random(5) < 0.2
        before, after = before * DECAY + fired, after * DECAY + answered
        for k, (i, j) in enumerate(pairs):
            loss = 0.012 * after[j] if fired[i] else 0.0
            gain = 0.01 * before[i] if answered[j] else 0.0
            expected[k] = max(0.0, expected[k] - loss + gain)
        synapses.update_plasticity(fired.astype(np.int8), answered.astype(np.int8))
    np.testing.assert_allclose(synapses.data, expected, rtol=1e-12, atol=1e-15)


def ring_after_a_wave(symmetric: bool) -> dict[tuple[int, int], float]:
    """Let three neurons of one population fire in turn, a few times, and return their weights."""
    ring = cells(3)
    starts, targets = np.array([0, 2, 4, 5]), np.array([1, 2, 0, 2, 1])
    synapses = Projection(
        ring,
        ring,
        weight=0.5,
        topology=(starts, targets, np.full(5, 0.5)),
        plasticity="stdp",
        symmetric=symmetric,
    )
    wave = np.zeros((100, 3))
    for neuron in range(3):
        wave[5 * neuron :: 50, neuron] = 30.0
    drive = TimedArray(wave)
    drive.target = ring
    Network(ring, synapses, drive).run(0.1)
    pairs = [(0, 1), (0, 2), (1, 0), (1, 2), (2, 1)]
    return dict(zip(pairs, synapses.data.tolist(), strict=True))


def test_a_population_learns_which_of_its_neurons_fires_first() -> None:
    """A wave from neuron 0 to neuron 2 strengthens the forward and weakens the backward weights."""
    weights = ring_after_a_wave(symmetric=False)
    assert min(weights[0, 1], weights[0, 2], weights[1, 2]) > 0.505
    assert max(weights[1, 0], weights[2, 1]) < 0.495


def test_a_symmetric_projection_averages_both_directions() -> None:
    """Both directions get one weight, and a connection in one direction learns as before."""
    weights, free = ring_after_a_wave(symmetric=True), ring_after_a_wave(symmetric=False)
    assert weights[0, 1] == weights[1, 0] == pytest.approx((free[0, 1] + free[1, 0]) / 2)
    assert weights[1, 2] == weights[2, 1] == pytest.approx((free[1, 2] + free[2, 1]) / 2)
    assert weights[0, 2] == free[0, 2]


def test_two_populations_have_no_symmetric_projection() -> None:
    """There is no opposite connection within the projection to average with."""
    with pytest.raises(
        ValueError, match="symmetric needs a projection from a population to itself"
    ):
        Projection(cells(2), cells(2), weight=0.5, plasticity="stdp", symmetric=True)


def feedback(weight: float, fim_lambda: float) -> tuple[float, float]:
    """Run two source neurons, one silent, and return the weights of the active and the silent one."""
    source, target = cells(2), cells(1)
    drive = StepCurrent(onset=0, offset=10, amplitude=30.0)
    drive.target = source
    silent = source.neurons[1]
    silent.v_threshold = 1e9
    synapses = Projection(source, target, weight, topology="all_to_all")
    Network(source, target, synapses, drive, fim_lambda=fim_lambda).run(0.01)
    return float(synapses.data[0]), float(synapses.data[1])


@pytest.mark.parametrize("sign", [1.0, -1.0], ids=["excitatory", "inhibitory"])
def test_the_feedback_weakens_the_more_active_neurons(sign: float) -> None:
    """Ten steps with one of two neurons active move both strengths by a quarter of the factor."""
    active, silent = feedback(0.5 * sign, fim_lambda=0.1)
    assert active == pytest.approx(sign * 0.25)
    assert silent == pytest.approx(sign * 0.75)
    active, silent = feedback(0.5 * sign, fim_lambda=1.0)
    assert active == 0.0
    assert silent == pytest.approx(sign * 3.0)
