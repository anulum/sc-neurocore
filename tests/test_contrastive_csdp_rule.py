# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestCSDPRule from former test_contrastive.py

"""Test contrastive signal-dependent plasticity (Ororbia, 2024) for one layer."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.contrastive import CSDPRule
from tests.contrastive_support import FloatArray

WEIGHTS = np.array([[0.2, 0.4, 0.6], [0.1, 0.3, 0.5]])
PRE = np.array([1.0, 0.0, 0.5])
#: Activities with a goodness of 0.0625 + 0.5625 = 0.625.
POST = np.array([0.25, 0.75])


def taken_for_real(goodness: float, threshold: float) -> float:
    """Give the probability with which the layer takes a sample for a real one."""
    return float(1.0 / (1.0 + np.exp(threshold - goodness)))


def test_a_real_sample_strengthens_by_how_wrong_the_answer_is() -> None:
    """The product of the activities is weighted with one minus the probability."""
    signal = 1.0 - taken_for_real(0.625, threshold=1.0)
    expected = WEIGHTS + 0.2 * signal * np.outer(POST, PRE) - 0.05 * WEIGHTS
    rule = CSDPRule(lr=0.2, decay=0.05, threshold=1.0)
    np.testing.assert_allclose(rule.positive_update(WEIGHTS, PRE, POST), expected, rtol=1e-14)


def test_a_spoilt_sample_weakens_by_how_wrong_the_answer_is() -> None:
    """The product of the activities is weighted with the probability, and nothing decays."""
    signal = taken_for_real(0.625, threshold=1.0)
    expected = WEIGHTS - 0.2 * signal * np.outer(POST, PRE)
    rule = CSDPRule(lr=0.2, decay=0.05, threshold=1.0)
    np.testing.assert_allclose(rule.negative_update(WEIGHTS, PRE, POST), expected, rtol=1e-14)


def test_the_update_climbs_down_the_contrastive_loss() -> None:
    """The weighted activities are the slope of the loss of the paper, but for a factor of two."""
    rule = CSDPRule(threshold=1.5)

    def loss(activities: FloatArray, positive: bool) -> float:
        chance = taken_for_real(rule.goodness(activities), threshold=1.5)
        return -float(np.log(chance if positive else 1.0 - chance))

    activities, step = np.array([0.3, 0.9, 0.6]), 1e-6
    for positive in (True, False):
        slopes = [
            (loss(activities + move, positive) - loss(activities - move, positive)) / (2 * step)
            for move in step * np.eye(3)
        ]
        direction = -1.0 if positive else 1.0
        modulated = rule.modulated(activities, positive=positive)
        np.testing.assert_allclose(slopes, direction * 2.0 * modulated, rtol=1e-7)


@pytest.mark.parametrize("positive", [True, False])
def test_the_signal_fades_on_the_right_side_of_the_threshold(positive: bool) -> None:
    """At the threshold it is one half; far off it is zero on one side and one on the other."""
    rule = CSDPRule(threshold=9.0)
    np.testing.assert_allclose(rule.modulated(np.array([3.0]), positive=positive), [1.5])
    weak, strong = np.array([1e-3]), np.array([100.0])
    right, wrong = (strong, weak) if positive else (weak, strong)
    np.testing.assert_allclose(rule.modulated(wrong, positive=positive) / wrong, 1.0, atol=2e-4)
    np.testing.assert_allclose(rule.modulated(right, positive=positive) / right, 0.0, atol=2e-4)


def test_a_step_takes_the_real_sample_first() -> None:
    """The spoilt sample changes the weights that the real one has left."""
    rule = CSDPRule(lr=0.1, decay=0.01, threshold=0.5)
    other_pre, other_post = np.array([0.0, 1.0, 1.0]), np.array([0.5, 0.5])
    after_real = rule.positive_update(WEIGHTS, PRE, POST)
    np.testing.assert_array_equal(
        rule.contrastive_step(WEIGHTS, PRE, POST, other_pre, other_post),
        rule.negative_update(after_real, other_pre, other_post),
    )


def test_a_layer_learns_to_tell_real_samples_from_spoilt_ones() -> None:
    """The goodness of real samples settles above the threshold, that of spoilt ones below it."""
    rng = np.random.default_rng(0)
    patterns = rng.random((4, 64)) < 0.3

    def real() -> FloatArray:
        noisy: FloatArray = 0.9 * patterns[rng.integers(4)] + 0.1 * rng.random(64)
        return noisy

    def answer(weights: FloatArray, sample: FloatArray) -> FloatArray:
        return np.asarray((weights @ sample).clip(0, 1), dtype=np.float64)

    rule = CSDPRule()
    weights: FloatArray = 0.1 * rng.standard_normal((32, 64))
    for _ in range(1000):
        good, bad = real(), rng.permuted(real())
        weights = rule.contrastive_step(
            weights, good, answer(weights, good), bad, answer(weights, bad)
        )
    goodness = [
        (rule.goodness(answer(weights, real())), rule.goodness(answer(weights, spoilt)))
        for spoilt in (rng.permuted(real()) for _ in range(200))
    ]
    of_real, of_spoilt = np.mean(goodness, axis=0)
    assert of_real > rule.threshold > 2 * of_spoilt


def test_goodness_is_the_sum_of_squares() -> None:
    """The activities 1, -2 and 0.5 have a goodness of 5.25."""
    assert CSDPRule().goodness(np.array([1.0, -2.0, 0.5])) == 5.25


def test_activities_must_be_finite() -> None:
    """Neither the goodness nor the signal takes a value that is not a number."""
    with pytest.raises(ValueError, match="activations must contain only finite values"):
        CSDPRule().goodness(np.array([1.0, np.nan]))
    with pytest.raises(ValueError, match="activations must contain only finite values"):
        CSDPRule().modulated(np.array([np.inf]), positive=True)


@pytest.mark.parametrize(
    ("lr", "decay", "threshold", "message"),
    [
        (np.nan, 0.0, 1.0, "lr must be finite"),
        (-0.1, 0.0, 1.0, "lr must be non-negative"),
        (0.1, np.inf, 1.0, "decay must be finite"),
        (0.1, -0.1, 1.0, "decay must be non-negative"),
        (0.1, 0.0, np.nan, "threshold must be finite"),
        (0.1, 0.0, -1.0, "threshold must be non-negative"),
    ],
)
def test_a_parameter_out_of_range_is_refused(
    lr: float, decay: float, threshold: float, message: str
) -> None:
    """Every parameter has to be finite and not negative."""
    with pytest.raises(ValueError, match=message):
        CSDPRule(lr=lr, decay=decay, threshold=threshold)


@pytest.mark.parametrize(
    ("pre", "post", "message"),
    [
        (np.ones((2, 2)), np.ones(2), "pre_spikes must be a 1-D array"),
        (np.ones(3), np.ones((2, 1)), "post_spikes must be a 1-D array"),
        (np.array([1.0, np.inf]), np.ones(2), "pre_spikes must contain only finite values"),
    ],
)
def test_activities_of_a_wrong_form_are_refused(
    pre: FloatArray, post: FloatArray, message: str
) -> None:
    """Both sides of the connections are vectors of numbers."""
    with pytest.raises(ValueError, match=message):
        CSDPRule().positive_update(np.ones((2, 2)), pre, post)


@pytest.mark.parametrize(
    ("weights", "message"),
    [
        (np.ones(4), "weights must be a 2-D array"),
        (np.array([[1.0, np.nan], [0.0, 1.0]]), "weights must contain only finite values"),
        (np.ones((3, 2)), "weights must have shape"),
    ],
)
def test_weights_of_a_wrong_form_are_refused(weights: FloatArray, message: str) -> None:
    """The weights are a matrix with one row for each neuron and one column for each input."""
    with pytest.raises(ValueError, match=message):
        CSDPRule().negative_update(weights, np.ones(2), np.ones(2))
