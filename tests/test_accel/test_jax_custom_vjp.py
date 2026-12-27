# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for explicit JAX surrogate execution paths

"""The two routes of the surrogate gradient on JAX."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp

from sc_neurocore.accel.jax_backend import (
    JAX_SURROGATE_PATHS,
    jax_surrogate_gradient_step,
    jax_surrogate_loss,
)


def _numpy_fast_sigmoid_proxy(
    values: npt.NDArray[np.float64], beta: float, threshold: float
) -> npt.NDArray[np.float64]:
    """Return the function whose slope the backward pass uses."""
    centered = values - threshold
    proxy: npt.NDArray[np.float64] = centered / (1.0 + np.abs(beta * centered))
    return proxy


def test_jax_surrogate_paths_are_explicit() -> None:
    """Both routes are named."""
    assert JAX_SURROGATE_PATHS == ("custom_vjp", "legacy_stop_gradient")


def test_custom_vjp_gradient_matches_numpy_proxy_finite_difference() -> None:
    """In one step the gradient of the weights is the chain rule with that slope."""
    beta, threshold, eps = 6.0, 1.0, 1e-6
    x = np.array([[1.0, 0.4], [0.2, 1.5]])
    targets = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    weights = np.array([[0.5, 0.3], [0.9, 0.7], [1.2, -0.1]])

    voltages = x @ weights.T
    slope = (
        _numpy_fast_sigmoid_proxy(voltages + eps, beta, threshold)
        - _numpy_fast_sigmoid_proxy(voltages - eps, beta, threshold)
    ) / (2.0 * eps)
    spikes = (voltages >= threshold).astype(float)
    assert 0 < spikes.sum() < spikes.size
    softmax = np.exp(spikes) / np.exp(spikes).sum(axis=1, keepdims=True)
    expected = ((softmax - targets) * slope).T @ x / len(x)

    gradient = jax.grad(
        lambda matrix: jax_surrogate_loss(
            [matrix], jnp.asarray(x), jnp.asarray(targets), 1, beta, threshold
        )
    )(jnp.asarray(weights))
    np.testing.assert_allclose(np.asarray(gradient), expected, rtol=1e-6)


def test_jax_surrogate_loss_rejects_unknown_path() -> None:
    """A misspelt route is not replaced by another one."""
    x = jnp.asarray([[1.2, 0.0]], dtype=jnp.float32)
    targets = jnp.asarray([[1.0, 0.0]], dtype=jnp.float32)
    weights = [jnp.asarray([[0.5, 0.1], [0.0, 0.4]], dtype=jnp.float32)]

    with pytest.raises(ValueError, match="surrogate_path"):
        jax_surrogate_loss(weights, x, targets, surrogate_path="unknown")


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"n_steps": 0}, "n_steps"),
        ({"beta": 0.0}, "beta"),
        ({"threshold": np.inf}, "threshold"),
    ],
)
def test_jax_surrogate_loss_rejects_invalid_training_parameters(
    kwargs: dict[str, Any], match: str
) -> None:
    """The refusal names the parameter."""
    x = jnp.asarray([[1.2, 0.0]], dtype=jnp.float32)
    targets = jnp.asarray([[1.0, 0.0]], dtype=jnp.float32)
    weights = [jnp.asarray([[0.5, 0.1], [0.0, 0.4]], dtype=jnp.float32)]

    with pytest.raises(ValueError, match=match):
        jax_surrogate_loss(weights, x, targets, **kwargs)


def test_jax_surrogate_loss_rejects_shape_mismatches_before_jax_matmul() -> None:
    """The refusal names the layer that does not fit."""
    x = jnp.asarray([[1.0, 0.2, 0.1]], dtype=jnp.float32)
    targets = jnp.asarray([[1.0, 0.0]], dtype=jnp.float32)
    weights = [jnp.asarray([[0.5, -0.2], [0.1, 0.4]], dtype=jnp.float32)]

    with pytest.raises(ValueError, match="input dimension"):
        jax_surrogate_loss(weights, x, targets)


@pytest.mark.parametrize(
    ("weights", "x", "targets", "match"),
    [
        ([], np.ones((1, 2)), np.ones((1, 2)), "at least one layer"),
        ([np.ones((2, 2))], np.ones(2), np.ones((1, 2)), "x must be 2-D, got 1-D"),
        ([np.ones((2, 2))], np.ones((1, 2)), np.ones(2), "targets must be 2-D, got 1-D"),
        ([np.ones((2, 2))], np.ones((3, 2)), np.ones((1, 2)), "does not match x batch"),
        ([np.ones((2, 2))], np.ones((0, 2)), np.ones((0, 2)), "x must not have empty dimensions"),
        ([np.ones(2)], np.ones((1, 2)), np.ones((1, 2)), "must be 2-D, got 1-D"),
        ([np.ones((0, 2))], np.ones((1, 2)), np.ones((1, 2)), "must not have empty dimensions"),
        ([np.ones((2, 2))], np.ones((1, 2)), np.ones((1, 3)), "targets output dimension 3"),
    ],
)
def test_jax_surrogate_loss_rejects_arrays_that_do_not_fit_together(
    weights: Any, x: Any, targets: Any, match: str
) -> None:
    """The refusal names the array and the dimension."""
    with pytest.raises(ValueError, match=match):
        jax_surrogate_loss(weights, x, targets)


def test_jax_surrogate_loss_rejects_nonfinite_concrete_inputs() -> None:
    """A value that is not a number would spoil every weight."""
    x = jnp.asarray([[1.0, np.nan]], dtype=jnp.float32)
    targets = jnp.asarray([[1.0, 0.0]], dtype=jnp.float32)
    weights = [jnp.asarray([[0.5, -0.2], [0.1, 0.4]], dtype=jnp.float32)]

    with pytest.raises(ValueError, match="finite"):
        jax_surrogate_loss(weights, x, targets)


def test_jax_surrogate_gradient_step_rejects_invalid_learning_rate() -> None:
    """The learning rate is a positive number."""
    x = jnp.asarray([[1.0, 0.2]], dtype=jnp.float32)
    targets = jnp.asarray([[1.0, 0.0]], dtype=jnp.float32)
    weights = [jnp.asarray([[0.5, -0.2], [0.1, 0.4]], dtype=jnp.float32)]

    with pytest.raises(ValueError, match="lr"):
        jax_surrogate_gradient_step(weights, x, targets, lr=np.nan)


def test_jax_surrogate_gradient_step_rejects_an_empty_batch() -> None:
    """The mean loss of no samples is not a number, and no weight learns from it."""
    with pytest.raises(ValueError, match="x must not have empty dimensions"):
        jax_surrogate_gradient_step([np.ones((2, 2))], np.ones((0, 2)), np.ones((0, 2)))


def test_custom_vjp_path_supports_jit_vmap_grad() -> None:
    """The loss can be compiled and mapped over several networks."""
    x = jnp.asarray([[1.1, 0.3], [0.8, 0.6]], dtype=jnp.float32)
    targets = jnp.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=jnp.float32)
    weight_batch = jnp.asarray(
        [
            [[0.6, -0.1], [0.2, 0.4]],
            [[0.4, 0.2], [-0.3, 0.5]],
        ],
        dtype=jnp.float32,
    )

    def loss_for_weight(weight_matrix: Any) -> Any:
        return jax_surrogate_loss(
            [weight_matrix],
            x,
            targets,
            n_steps=4,
            beta=6.0,
            surrogate_path="custom_vjp",
        )

    grad_fn = jax.jit(jax.vmap(jax.grad(loss_for_weight)))
    gradients = grad_fn(weight_batch)

    assert gradients.shape == weight_batch.shape
    assert np.isfinite(np.asarray(gradients)).all()


def test_gradient_step_supports_both_paths() -> None:
    """Both routes give finite weights and a finite loss."""
    x = jnp.asarray([[1.0, 0.2], [0.3, 1.1]], dtype=jnp.float32)
    targets = jnp.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=jnp.float32)
    initial = [jnp.asarray([[0.5, -0.2], [0.1, 0.4]], dtype=jnp.float32)]

    for path in JAX_SURROGATE_PATHS:
        updated, loss_value = jax_surrogate_gradient_step(
            initial,
            x,
            targets,
            n_steps=5,
            lr=1e-2,
            beta=7.0,
            surrogate_path=path,
        )
        assert len(updated) == 1
        assert updated[0].shape == initial[0].shape
        assert np.isfinite(np.asarray(updated[0])).all()
        assert np.isfinite(loss_value)
