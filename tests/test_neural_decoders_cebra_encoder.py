# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the contrastive encoder

"""The contrastive encoder against its own formulas, written out a second time."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest

from sc_neurocore.analysis.spike_stats.neural_decoders import CEBRAEncoder

Array = npt.NDArray[np.float64]


def _weights(d_input: int, d_output: int, seed: int) -> list[Array]:
    """Draw the initial weights as the class text says."""
    rng = np.random.default_rng(seed)
    d_hidden = max(d_input, 2 * d_output)
    w1 = rng.normal(0.0, np.sqrt(2.0 / d_input), (d_hidden, d_input))
    w2 = rng.normal(0.0, np.sqrt(2.0 / d_hidden), (d_output, d_hidden))
    return [w1, np.zeros(d_hidden), w2, np.zeros(d_output)]


def _embed(weights: list[Array], x: Array) -> Array:
    """Compute the embedding of the class text."""
    w1, b1, w2, b2 = weights
    raw = np.maximum(x @ w1.T + b1, 0.0) @ w2.T + b2
    unit: Array = raw / np.linalg.norm(raw, axis=1, keepdims=True)
    return unit


def _loss(weights: list[Array], anchors: Array, positives: Array, temperature: float) -> float:
    """Compute the loss of the class text."""
    scores = _embed(weights, anchors) @ _embed(weights, positives).T / temperature
    return float(np.mean(np.log(np.exp(scores).sum(axis=1)) - np.diag(scores)))


def test_embedding_and_loss_follow_the_class_text() -> None:
    """Embedding and loss of an untrained encoder come from the weights of its seed."""
    x = np.random.default_rng(1).normal(size=(12, 5))
    encoder = CEBRAEncoder(d_input=5, d_output=3, temperature=0.7, seed=9)
    weights = _weights(5, 3, 9)
    np.testing.assert_allclose(encoder.encode(x), _embed(weights, x), rtol=1e-12)
    np.testing.assert_array_equal(encoder.transform(x), encoder.encode(x))
    # One sample alone takes another path through the matrix product than a row of many.
    np.testing.assert_allclose(encoder.encode(x[4]), encoder.encode(x)[4], rtol=1e-12)
    expected = _loss(weights, x[:-1], x[1:], 0.7)
    assert encoder.infonce_loss(x[:-1], x[1:]) == pytest.approx(expected, rel=1e-12)


def test_loss_without_any_order_is_the_logarithm_of_the_number() -> None:
    """For equal samples every partner is as likely, and the loss is ln n."""
    same = np.ones((16, 5))
    assert CEBRAEncoder(d_input=5).infonce_loss(same, same) == pytest.approx(np.log(16.0))


def test_loss_at_a_low_temperature_is_finite() -> None:
    """Scores of 10,000 do not overflow."""
    x = np.random.default_rng(2).normal(size=(8, 5))
    loss = CEBRAEncoder(d_input=5, temperature=1e-4).infonce_loss(x, x)
    assert loss == pytest.approx(0.0, abs=1e-9)


def test_one_step_goes_against_the_gradient() -> None:
    """A step of the training equals one with the gradient from differences of the loss."""
    x = np.random.default_rng(3).normal(size=(9, 4))
    rate, h = 0.05, 1e-6
    encoder = CEBRAEncoder(d_input=4, d_output=2, temperature=0.5, learning_rate=rate, seed=7)
    after = encoder.fit(x, n_steps=1, time_offset=2)

    weights = _weights(4, 2, 7)
    stepped = [w.copy() for w in weights]
    for w, new in zip(weights, stepped, strict=True):
        for index in np.ndindex(w.shape):
            value = w[index]
            sides = []
            for shift in (h, -h):
                w[index] = value + shift
                sides.append(_loss(weights, x[:-2], x[2:], 0.5))
            w[index] = value
            new[index] -= rate * (sides[0] - sides[1]) / (2.0 * h)
    # Differences with h = 1e-6 are good to about 1e-9.
    np.testing.assert_allclose(encoder.encode(x), _embed(stepped, x), atol=1e-7)
    assert after == pytest.approx(_loss(stepped, x[:-2], x[2:], 0.5), abs=1e-7)


def test_training_orders_a_slow_signal() -> None:
    """On samples that follow a slow angle the loss falls below that of no order."""
    angle = 2.0 * np.pi * np.arange(120) / 40.0
    x = np.column_stack([np.cos(angle), np.sin(angle), np.cos(2.0 * angle)])
    encoder = CEBRAEncoder(d_input=3, d_output=3, temperature=0.2, learning_rate=0.05, seed=1)
    assert encoder.fit(x, n_steps=200) < np.log(119.0) - 1.0


def test_cosine_similarity() -> None:
    """The matrix holds the cosine of each pair, and a vector of zeros has 0."""
    a = np.array([[3.0, 0.0], [0.0, 0.0]])
    b = np.array([[1.0, 1.0], [0.0, 2.0], [-5.0, 0.0]])
    expected = [[np.sqrt(0.5), 0.0, -1.0], [0.0, 0.0, 0.0]]
    np.testing.assert_allclose(CEBRAEncoder.cosine_similarity(a, b), expected, atol=1e-15)


@pytest.mark.parametrize("temperature", [0.0, -1.0, float("nan")])
def test_a_temperature_must_be_above_zero(temperature: float) -> None:
    """A loss without a temperature above zero has no meaning."""
    with pytest.raises(ValueError, match="temperature must be above zero"):
        CEBRAEncoder(temperature=temperature)


@pytest.mark.parametrize(("samples", "offset"), [(1, 1), (5, 4), (5, 0), (5, -1)])
def test_training_needs_two_pairs(samples: int, offset: int) -> None:
    """One pair has no negative sample, and an offset below 1 pairs nothing ahead."""
    with pytest.raises(ValueError, match="time_offset"):
        CEBRAEncoder(d_input=3).fit(np.ones((samples, 3)), time_offset=offset)
