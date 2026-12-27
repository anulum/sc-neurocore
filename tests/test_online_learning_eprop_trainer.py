# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the e-prop trainer

"""The e-prop trainer against sums written out over all earlier steps."""

from __future__ import annotations

from math import exp
from typing import Any

import numpy as np
import pytest

from sc_neurocore.online_learning import EpropTrainer

RATE = 1e-7


def _task(steps: int, trainer: EpropTrainer) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Draw input spikes and targets."""
    rng = np.random.default_rng(3)
    inputs = (rng.random((steps, trainer.n_inputs)) < 0.5).astype(float)
    return inputs, rng.random((steps, trainer.n_outputs))


def _run(trainer: EpropTrainer, inputs: np.ndarray[Any, Any]) -> tuple[np.ndarray[Any, Any], ...]:
    """Run the neurons in a plain loop: voltages before the reset, spikes and readout."""
    alpha, kappa = exp(-1.0 / trainer.tau_mem), exp(-1.0 / trainer.tau_trace)
    left, fired = np.zeros(trainer.n_neurons), np.zeros(trainer.n_neurons)
    out = np.zeros(trainer.n_outputs)
    voltages, spikes, readout = [], [], []
    for x in inputs:
        v = alpha * left + (1 - alpha) * (trainer.W_in @ x + trainer.W_rec @ fired)
        fired = (v >= trainer.threshold).astype(float)
        left = v - trainer.threshold * fired
        out = kappa * out + (1 - kappa) * trainer.W_out @ fired
        voltages.append(v)
        spikes.append(fired)
        readout.append(out)
    return np.array(voltages), np.array(spikes), np.array(readout)


def _trainer(**options: Any) -> EpropTrainer:
    """Make a small trainer whose neurons all fire often."""
    trainer = EpropTrainer(n_inputs=4, n_neurons=5, n_outputs=2, lr=RATE, **options)
    trainer.W_in = 4.0 * np.abs(trainer.W_in)
    return trainer


@pytest.mark.parametrize("times", [{}, {"tau_mem": 5.0, "tau_trace": 12.0}])
def test_the_weights_follow_the_sum_over_all_earlier_steps(times: dict[str, float]) -> None:
    """Every change equals the rule of the paper written out for each pair of neurons.

    An input at step r reaches the membrane at step s with ``(1 - a) a**(s - r)``, counts there with
    the pseudo-derivative, and reaches the readout at step t with ``(1 - k) k**(t - s)``.
    """
    trainer = _trainer(**times)
    inputs, targets = _task(25, trainer)
    before = trainer.W_in.copy(), trainer.W_rec.copy(), trainer.W_out.copy()
    voltages, spikes, readout = _run(trainer, inputs)
    assert spikes.sum(axis=0).min() >= 2
    trainer.train_sequence(inputs, targets)

    alpha, kappa = exp(-1.0 / trainer.tau_mem), exp(-1.0 / trainer.tau_trace)
    slope = 1.0 / (1.0 + 5.0 * np.abs(voltages - trainer.threshold)) ** 2
    delayed = np.vstack([np.zeros(5), spikes[:-1]])
    from_in, from_rec = np.zeros((5, 4)), np.zeros((5, 5))
    from_spikes = np.zeros((2, 5))
    for t in range(25):
        error = readout[t] - targets[t]
        signal = before[2].T @ error
        for s in range(t + 1):
            late = (1 - kappa) * kappa ** (t - s)
            from_spikes += late * np.outer(error, spikes[s])
            for r in range(s + 1):
                reach = late * (1 - alpha) * alpha ** (s - r) * signal * slope[s]
                from_in += np.outer(reach, inputs[r])
                from_rec += np.outer(reach, delayed[r])
    np.fill_diagonal(from_rec, 0.0)
    after = trainer.W_in, trainer.W_rec, trainer.W_out
    for old, new, gradient in zip(before, after, (from_in, from_rec, from_spikes), strict=True):
        np.testing.assert_allclose((old - new) / RATE, gradient, rtol=1e-4, atol=1e-6)


def test_the_readout_weights_follow_the_slope_of_the_loss() -> None:
    """The change of a readout weight is the difference quotient of the summed loss."""
    trainer = _trainer()
    inputs, targets = _task(30, trainer)
    weights = trainer.W_out.copy()

    def loss(change: float) -> float:
        trainer.W_out = weights.copy()
        trainer.W_out[1, 2] += change
        return 0.5 * float(np.sum((trainer.predict_sequence(inputs) - targets) ** 2))

    slope = (loss(1e-4) - loss(-1e-4)) / 2e-4
    trainer.W_out = weights.copy()
    trainer.train_sequence(inputs, targets)
    assert abs(slope) > 1e-3
    assert (weights - trainer.W_out)[1, 2] / RATE == pytest.approx(slope, rel=1e-4)


def test_a_step_reports_spikes_readout_and_loss() -> None:
    """The results of the steps are those of the plain loop."""
    trainer = _trainer()
    inputs, targets = _task(12, trainer)
    _, spikes, readout = _run(trainer, inputs)
    for x, target, fired, out in zip(inputs, targets, spikes, readout, strict=True):
        result = trainer.step(x, target)
        np.testing.assert_array_equal(result["spikes"], fired)
        np.testing.assert_allclose(result["output"], out, atol=1e-5)
        assert result["loss"] == pytest.approx(0.5 * np.sum((out - target) ** 2), abs=1e-5)


def test_without_a_target_nothing_is_learned() -> None:
    """A prediction leaves the weights alone and starts from a cleared state."""
    trainer = _trainer()
    inputs, _ = _task(12, trainer)
    before = trainer.W_in.copy(), trainer.W_rec.copy(), trainer.W_out.copy()
    first = trainer.predict_sequence(inputs)
    np.testing.assert_allclose(first, _run(trainer, inputs)[2], atol=1e-12)
    np.testing.assert_array_equal(trainer.predict_sequence(inputs), first)
    assert "loss" not in trainer.step(inputs[0])
    for old, new in zip(before, (trainer.W_in, trainer.W_rec, trainer.W_out), strict=True):
        np.testing.assert_array_equal(old, new)
    assert trainer.predict_sequence(np.empty((0, 4))).shape == (0, 2)


def test_training_lowers_the_loss_and_adds_no_self_connection() -> None:
    """Repeated training on one sequence brings the readout to its target."""
    trainer = EpropTrainer(n_inputs=4, n_neurons=32, n_outputs=2, lr=0.05)
    trainer.W_in *= 4.0
    inputs = (np.random.default_rng(5).random((60, 4)) < 0.5).astype(float)
    targets = np.tile([0.5, 0.0], (60, 1))
    losses = [trainer.train_sequence(inputs, targets) for _ in range(40)]
    assert losses[-1] < 0.5 * losses[0]
    np.testing.assert_array_equal(np.diag(trainer.W_rec), np.zeros(32))


def test_inputs_and_targets_need_the_same_steps() -> None:
    """A target is never left out without a word."""
    trainer = _trainer()
    with pytest.raises(ValueError, match="zip"):
        trainer.train_sequence(np.zeros((3, 4)), np.zeros((2, 2)))


def test_the_memory_is_that_of_the_traces() -> None:
    """Voltages, spikes, three filtered signals and the readout, and one trace per synapse."""
    trainer = EpropTrainer(n_inputs=10, n_neurons=20, n_outputs=5)
    assert trainer.memory_per_step == 4 * 20 + 10 + 5 + 20 * 10 + 20 * 20
    before = trainer.memory_per_step
    trainer.train_sequence(np.ones((50, 10)), np.ones((50, 5)))
    assert trainer.memory_per_step == before
