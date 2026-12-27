# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Critical weight, activity, memory and readout of the reservoir

"""Hold the spiking reservoir against its critical weight, hand-made runs and direct solutions.

The formula of the critical weight belongs to the mean of the weights. Before, the weights had the
mean zero and half of that value as spread, so that no size and no input brought the network near
the critical state, and the distance from it was read off the share of firing neurons.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sc_neurocore.reservoir import AutoCriticalReservoir, ReservoirMetrics

Array = np.ndarray[Any, Any]


def test_the_mean_weight_lies_below_the_critical_one() -> None:
    """The weights have 0.9 and 0.5 of threshold / (leak N p) as mean and spread, at random places."""
    reservoir = AutoCriticalReservoir(
        n_inputs=1, n_neurons=400, threshold=2.0, leak=0.2, connectivity=0.25
    )
    weights = reservoir.W_res[reservoir.W_res != 0]

    assert reservoir.w_critical == pytest.approx(2.0 / (0.2 * 400 * 0.25))
    assert weights.mean() == pytest.approx(0.9 * reservoir.w_critical, rel=0.02)
    assert weights.std() == pytest.approx(0.5 * reservoir.w_critical, rel=0.02)
    assert weights.size == pytest.approx(0.25 * 400**2, rel=0.03)
    assert not np.diag(reservoir.W_res).any()


def test_weights_around_zero_give_the_former_network() -> None:
    """Relative weight 0 keeps every weight of the versions up to 4.3.0, so that runs repeat."""
    rng = np.random.RandomState(7)
    mask = rng.random((60, 60)) < 0.1
    np.fill_diagonal(mask, False)
    recurrent = rng.randn(60, 60) * (1.0 / (2.0 * 0.1 * 6.0)) * mask

    reservoir = AutoCriticalReservoir(n_inputs=3, n_neurons=60, seed=7, relative_weight=0.0)

    np.testing.assert_allclose(reservoir.W_res, recurrent, rtol=1e-14)
    np.testing.assert_array_equal(reservoir.W_in, rng.randn(60, 3) * np.sqrt(2.0 / 3))


def _evenly_driven(relative_weight: float, neurons: int = 300) -> tuple[Any, Array]:
    """Return a reservoir in which each neuron has a noisy input of its own, and the inputs."""
    reservoir = AutoCriticalReservoir(
        n_inputs=neurons, n_neurons=neurons, relative_weight=relative_weight
    )
    reservoir.W_in = np.eye(neurons)
    return reservoir, 3.0 * np.random.default_rng(1).random((300, neurons))


@pytest.mark.parametrize("relative_weight", [0.0, 0.4, 0.8])
def test_a_spike_changes_as_many_as_its_weights_say(relative_weight: float) -> None:
    """With membranes spread evenly, one changes for each threshold that the weights add up to."""
    reservoir, inputs = _evenly_driven(relative_weight)
    kicks = reservoir.leak * np.abs(reservoir.W_res).sum(axis=0).mean() / reservoir.threshold

    metrics = reservoir.metrics(inputs)

    assert metrics.branching_ratio == pytest.approx(kicks, abs=0.12)
    assert metrics.criticality_error == abs(metrics.branching_ratio - 1.0)


def test_the_network_runs_away_above_the_critical_weight() -> None:
    """The same input makes a minority fire below the critical weight and nearly all above it."""
    below, inputs = _evenly_driven(0.8)
    above, _ = _evenly_driven(1.2)

    assert below.run(inputs).mean() < 0.5
    assert above.run(inputs).mean() > 0.95


def _remembered(relative_weight: float, seed: int) -> float:
    """Return the sum of the squared correlations with the inputs one to eight steps back."""
    signal = np.random.default_rng(seed).random(1000)
    reservoir = AutoCriticalReservoir(
        n_inputs=1, n_neurons=200, n_outputs=8, seed=seed, relative_weight=relative_weight
    )
    states = reservoir.run(5.0 * signal[:, None])
    past = np.stack([np.roll(signal, delay) for delay in range(1, 9)], axis=1)
    reservoir.fit_readout(states[50:700], past[50:700], ridge=1.0)
    answers = reservoir.predict(states[700:])
    return float(
        sum(np.corrcoef(answers[:, k], past[700:, k])[0, 1] ** 2 for k in range(past.shape[1]))
    )


def test_recurrence_near_the_critical_weight_lengthens_the_memory() -> None:
    """Mean weights below the critical one keep more of the past than weights around zero."""
    near, around_zero = (
        np.mean([_remembered(relative, seed) for seed in range(3)]) for relative in (0.9, 0.0)
    )

    assert near > 1.4 * around_zero


def test_a_neuron_integrates_leaks_and_keeps_the_rest() -> None:
    """Half of the way to 1.5 each step: 0.75, 1.125 with a spike, 0.8125, 1.15625 with a spike."""
    reservoir = AutoCriticalReservoir(n_inputs=1, n_neurons=1, leak=0.5)
    reservoir.W_in = np.array([[1.0]])

    assert reservoir.run(np.full((4, 1), 1.5)).ravel().tolist() == [0.0, 1.0, 0.0, 1.0]


def test_every_run_starts_from_rest() -> None:
    """A run does not depend on the steps before it, single steps continue."""
    reservoir = AutoCriticalReservoir(n_inputs=2, n_neurons=80)
    inputs = 5.0 * np.random.default_rng(3).random((40, 2))

    first = reservoir.run(inputs)
    second = reservoir.run(inputs)
    reservoir.reset()
    steps = np.array([reservoir.step(x) for x in inputs])

    assert first.any()
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(first, steps)


def _flips(reservoir: AutoCriticalReservoir, inputs: Array) -> float:
    """Repeat each step once for every neuron with its last spike flipped, and count changes."""
    potential, spikes, counts = np.zeros(reservoir.n_neurons), np.zeros(reservoir.n_neurons), []
    for x in inputs:
        kept = (1 - reservoir.leak) * potential + reservoir.leak * (reservoir.W_in @ x)
        fires = kept + reservoir.leak * (reservoir.W_res @ spikes) >= reservoir.threshold
        for neuron in range(reservoir.n_neurons):
            other = spikes.copy()
            other[neuron] = 1 - other[neuron]
            changed = kept + reservoir.leak * (reservoir.W_res @ other) >= reservoir.threshold
            counts.append(np.sum(changed != fires))
        potential = kept + reservoir.leak * (reservoir.W_res @ spikes) - reservoir.threshold * fires
        spikes = fires.astype(float)
    return float(np.mean(counts))


def test_the_metrics_are_those_of_the_run() -> None:
    """Activity, rank, branching ratio and radius agree with direct computations."""
    reservoir = AutoCriticalReservoir(n_inputs=1, n_neurons=40)
    inputs = 6.0 * np.random.default_rng(5).random((60, 1))
    states = reservoir.run(inputs)

    metrics = reservoir.metrics(inputs)

    assert metrics.firing_fraction == states.mean() > 0
    assert metrics.kernel_quality == np.linalg.matrix_rank(states) / 60
    assert metrics.branching_ratio == pytest.approx(_flips(reservoir, inputs))
    assert metrics.spectral_radius == np.abs(np.linalg.eigvals(reservoir.W_res)).max()


def test_a_silent_network_is_far_from_critical() -> None:
    """Without input nothing fires, one more spike changes nothing and the distance is 1."""
    metrics = AutoCriticalReservoir(n_inputs=1, n_neurons=50).metrics(np.zeros((20, 1)))

    assert (metrics.firing_fraction, metrics.kernel_quality) == (0.0, 0.0)
    assert (metrics.branching_ratio, metrics.criticality_error) == (0.0, 1.0)


def test_the_summary_names_all_numbers() -> None:
    """One line holds the five values."""
    metrics = ReservoirMetrics(0.25, 0.1, 0.5, 9.0, 0.9)

    assert metrics.summary() == (
        "Reservoir: firing=0.250, branching=0.90, criticality_err=0.10, kernel_q=0.500, "
        "spectral_r=9.000"
    )


def test_the_readout_solves_the_ridge_problem() -> None:
    """The weights are the least-squares solution with the penalty as further rows."""
    rng = np.random.default_rng(2)
    states, targets = rng.random((50, 20)), rng.random((50, 3))
    reservoir = AutoCriticalReservoir(n_inputs=1, n_neurons=20, n_outputs=3)

    reservoir.fit_readout(states, targets, ridge=0.25)

    rows, values = np.vstack([states, 0.5 * np.eye(20)]), np.vstack([targets, np.zeros((20, 3))])
    np.testing.assert_allclose(reservoir.W_out.T, np.linalg.lstsq(rows, values)[0], atol=1e-10)
    np.testing.assert_allclose(reservoir.predict(states), states @ reservoir.W_out.T)


def test_training_and_prediction_use_a_run_each() -> None:
    """The short form equals the three calls."""
    rng = np.random.default_rng(4)
    train, targets, test = 5 * rng.random((80, 2)), rng.random((80, 1)), 5 * rng.random((30, 2))
    short, long = (AutoCriticalReservoir(n_inputs=2, n_neurons=50, n_outputs=1) for _ in range(2))

    predicted = short.train_and_predict(train, targets, test)
    long.fit_readout(long.run(train), targets)

    np.testing.assert_array_equal(predicted, long.predict(long.run(test)))


@pytest.mark.parametrize(
    ("setting", "message"),
    [
        ({"n_inputs": 0}, "n_inputs must be at least 1, got 0"),
        ({"n_neurons": 0}, "n_neurons must be at least 1, got 0"),
        ({"n_outputs": -1}, "n_outputs must be at least 1, got -1"),
        ({"threshold": 0.0}, "threshold must be a finite number above 0, got 0.0"),
        ({"leak": 0.0}, "leak must be above 0 and at most 1, got 0.0"),
        ({"connectivity": 1.5}, "connectivity must be above 0 and at most 1, got 1.5"),
        ({"relative_weight": float("nan")}, "relative_weight must be a finite number from 0"),
    ],
)
def test_a_network_without_a_meaning_is_refused(setting: dict[str, Any], message: str) -> None:
    """The refusal names the parameter and its value."""
    with pytest.raises(ValueError, match=message):
        AutoCriticalReservoir(**{"n_inputs": 1, "n_neurons": 10, **setting})


def test_inputs_without_a_meaning_are_refused() -> None:
    """A wrong number of channels, a missing value and a run of no steps are refused."""
    reservoir = AutoCriticalReservoir(n_inputs=2, n_neurons=10)

    with pytest.raises(ValueError, match="a step takes 2 finite inputs"):
        reservoir.run(np.ones((5, 3)))
    with pytest.raises(ValueError, match="a step takes 2 finite inputs"):
        reservoir.step(np.array([1.0, np.nan]))
    with pytest.raises(ValueError, match="inputs must hold at least one step"):
        reservoir.metrics(np.empty((0, 2)))
