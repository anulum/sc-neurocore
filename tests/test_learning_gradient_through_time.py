# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the gradient through time

"""The gradient learners against the chain rule written out in plain loops."""

from __future__ import annotations

from math import exp
from typing import Any

import numpy as np
import pytest

from sc_neurocore.learning.advanced import BPTTLearner, MetaLearner, TBPTTLearner
from sc_neurocore.network.network import Network
from sc_neurocore.network.population import Population
from sc_neurocore.network.projection import Projection

RATE = 1e-9
STEPS = 40
NOISELESS = {"noise_std": 0.0, "v_threshold": 0.8, "v_rest": 0.1, "v_reset": -0.1, "dt": 0.5}
REFRACTORY = {**NOISELESS, "tau_mem": 6.0, "resistance": 1.5, "refractory_period": 2}
EXACT_FLOW = {"tau": 6.0, "resistance": 9.0, "v_threshold": 0.8, "v_rest": 0.1, "dt": 0.5}


def _network(model: str, params: dict[str, Any], weight: float = 0.5) -> tuple[Network, Projection]:
    """Make four inputs that fire on demand and three outputs of the given model."""
    source = Population("StochasticLIFNeuron", n=4, params={"noise_std": 0.0, "v_threshold": 0.5})
    target = Population(model, n=3, params=params)
    projection = Projection(source, target, weight=weight, probability=1.0)
    projection.data[:] = weight * np.linspace(0.6, 1.4, projection.data.size)
    return Network(source, target, projection), projection


def _case() -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Return input currents, where 1 makes an input fire at once, and targets."""
    rng = np.random.default_rng(3)
    return (rng.random((STEPS, 4)) < 0.4).astype(float), (rng.random((STEPS, 3)) < 0.3).astype(
        float
    )


def _by_hand(
    weights: np.ndarray[Any, Any],
    model: str,
    params: dict[str, Any],
    window: int,
) -> tuple[np.ndarray[Any, Any], int]:
    """Return the gradient, divided by the length of each window, and the number of spikes.

    A weight moves the voltage of its neuron at every step at which its input fired; what it moved
    leaks away and ends with a reset, a refractory step or the end of the window.
    """
    inputs, targets = _case()
    if model == "StochasticLIFNeuron":
        keep = 1.0 - params["dt"] / params["tau_mem"]
        gain = params["resistance"] * params["dt"]
    else:
        keep = exp(-params["dt"] / params["tau"])
        gain = params["resistance"] * (1.0 - keep)
    rest, reset = params["v_rest"], params.get("v_reset", 0.0)
    threshold, fired = params["v_threshold"], 0
    gradient = np.zeros((4, 3))
    for j in range(3):
        v, silent_steps, moved = rest, 0, np.zeros(4)
        for step in range(STEPS):
            if step % window == 0:
                moved = np.zeros(4)
            pre = inputs[step - 1] if step else np.zeros(4)
            if silent_steps:
                silent_steps -= 1
                v, moved = rest, np.zeros(4)
                continue
            v = rest + keep * (v - rest) + gain * float(pre @ weights[:, j])
            moved = keep * moved + gain * pre
            spike = v >= threshold
            slope = 25.0 / (1.0 + 25.0 * abs(v - threshold)) ** 2
            length = min(window, STEPS - step // window * window)
            gradient[:, j] += (spike - targets[step, j]) * slope * moved / length
            if spike:
                fired += 1
                v, moved = reset, np.zeros(4)
                silent_steps = params.get("refractory_period", 0)
    return gradient, fired


CASES = [("StochasticLIFNeuron", REFRACTORY), ("SCLapicqueLIFNeuron", EXACT_FLOW)]


@pytest.mark.parametrize(("model", "params"), CASES)
@pytest.mark.parametrize("window", [STEPS, 7, 1])
def test_the_gradient_goes_back_through_the_window(
    model: str, params: dict[str, Any], window: int
) -> None:
    """Every weight changes by the gradient of the chain rule, for each length of the window."""
    network, projection = _network(model, params)
    before = projection.data.copy()
    gradient, fired = _by_hand(before.reshape(4, 3), model, params, window)
    assert fired > 5
    TBPTTLearner(network, lambda s, t: 0.0, lr=RATE, k=window).train_step(*_case())
    np.testing.assert_allclose((before - projection.data) / RATE, gradient.ravel(), 1e-4)


@pytest.mark.parametrize(("model", "params"), CASES)
def test_the_whole_sequence_is_one_window(model: str, params: dict[str, Any]) -> None:
    """The learner without truncation changes the weights like one window over all steps."""
    changed = []
    for learner in (BPTTLearner, TBPTTLearner):
        network, projection = _network(model, params)
        options = {"k": STEPS} if learner is TBPTTLearner else {}
        learner(network, lambda s, t: 0.0, lr=0.1, **options).train_step(*_case())
        changed.append(projection.data.copy())
    np.testing.assert_array_equal(changed[0], changed[1])


def test_an_input_learns_from_a_spike_that_is_wanted_later() -> None:
    """An input at step 1 gets a larger weight for a target three steps after it."""
    network, projection = _network("StochasticLIFNeuron", {**NOISELESS, "tau_mem": 6.0}, 0.4)
    before = projection.data.reshape(4, 3).copy()
    inputs, targets = np.zeros((6, 4)), np.zeros((6, 3))
    inputs[0, 2], targets[4, 1] = 1.0, 1.0
    BPTTLearner(network, lambda s, t: 0.0, lr=1.0).train_step(inputs, targets)
    change = projection.data.reshape(4, 3) - before
    assert change[2, 1] > 0.0
    change[2, 1] = 0.0
    np.testing.assert_array_equal(change, np.zeros((4, 3)))


def test_a_noisy_spike_counts_from_the_threshold_on() -> None:
    """A neuron that noise alone made fire has the slope of the threshold, not of its reset."""
    params = {**NOISELESS, "tau_mem": 6.0, "noise_std": 5.0, "seed": 1}
    network, projection = _network("StochasticLIFNeuron", params, weight=1e-6)
    before = projection.data.copy()
    seen: list[np.ndarray[Any, Any]] = []

    def keep(spikes: np.ndarray[Any, Any], _targets: np.ndarray[Any, Any]) -> float:
        seen.append(spikes)
        return 0.0

    learner = BPTTLearner(network, keep, lr=RATE)
    learner.train_step(np.ones((2, 4)), np.zeros((2, 3)))
    assert seen[0][1].sum() > 0
    gain, threshold_slope = NOISELESS["dt"], 25.0
    expected = np.tile(seen[0][1] * threshold_slope * gain / 2, 4)
    fired = expected > 0
    np.testing.assert_allclose(
        ((before - projection.data) / RATE)[fired], expected[fired], rtol=1e-4
    )


@pytest.mark.parametrize("learner", [BPTTLearner, TBPTTLearner])
def test_a_neuron_with_another_membrane_is_refused(learner: type[BPTTLearner]) -> None:
    """Without the membrane equation there is no gradient through time."""
    network, projection = _network("FitzHughNagumoNeuron", {})
    before = projection.data.copy()
    with pytest.raises(NotImplementedError, match="not of FitzHughNagumoNeuron"):
        learner(network, lambda s, t: 0.0).train_step(*_case())
    np.testing.assert_array_equal(projection.data, before)


def test_the_meta_learner_moves_towards_the_mean_of_the_adapted_weights() -> None:
    """The outer step goes a third of the way to the mean over two tasks."""
    inputs, targets = _case()
    tasks = [(inputs, targets), (inputs[:20], 1.0 - targets[:20])]
    adapted = []
    for task in tasks:
        network, projection = _network("StochasticLIFNeuron", REFRACTORY)
        learner = BPTTLearner(network, lambda s, t: 0.0, lr=0.2)
        for _ in range(5):
            learner.train_step(*task)
        adapted.append(projection.data.copy())
    network, projection = _network("StochasticLIFNeuron", REFRACTORY)
    start = projection.data.copy()
    MetaLearner(network, inner_lr=0.2, outer_lr=1.0 / 3.0).outer_step(tasks)
    np.testing.assert_allclose(projection.data, start + (np.mean(adapted, axis=0) - start) / 3.0)
