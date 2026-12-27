# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for EWC_SCLayer lifelong learning utilities

"""The learning layer that protects the weights of earlier tasks."""

from __future__ import annotations

import os
import time

import numpy as np
import numpy.typing as npt
import pytest

from sc_neurocore.learning.lifelong import EWC_SCLayer
from tests.performance_guard import assert_load_tolerant_throughput


def _layer(
    n_inputs: int = 3, n_neurons: int = 2, length: int = 16, ewc_lambda: float = 10.0
) -> EWC_SCLayer:
    """Return a small layer with weights between 0 and 1."""
    return EWC_SCLayer(
        n_inputs=n_inputs, n_neurons=n_neurons, length=length, base_seed=1, ewc_lambda=ewc_lambda
    )


def _set(layer: EWC_SCLayer, weights: npt.ArrayLike) -> None:
    """Stand for a task that ends with these weights."""
    wanted = np.broadcast_to(np.asarray(weights, dtype=float), (layer.n_neurons, layer.n_inputs))
    for row, values in zip(layer.synapses, wanted, strict=True):
        for synapse, value in zip(row, values, strict=True):
            synapse.update_weight(float(value))


def test_a_new_layer_protects_nothing() -> None:
    """Without a task there is no penalty and no weight moves."""
    layer = _layer()
    before = layer.get_weights()
    assert layer.apply_ewc_penalty() == 0.0
    np.testing.assert_array_equal(layer.get_weights(), before)
    np.testing.assert_array_equal(layer.fisher_info, np.zeros((2, 3)))


def test_the_importance_is_the_mean_square_of_the_gradients() -> None:
    """For a Gaussian readout it is the mean square of each input over the variance of the noise."""
    rng = np.random.default_rng(4)
    layer = _layer(n_inputs=3, n_neurons=2)
    inputs = rng.random((40_000, 3)) * [1.0, 0.5, 0.0]
    noise = rng.normal(0.0, 0.5, (40_000, 2))
    gradients = (noise / 0.25)[:, :, None] * inputs[:, None, :]
    layer.consolidate_task(gradients)
    wanted = np.array([1.0, 0.25, 0.0]) / 3.0 / 0.25
    np.testing.assert_allclose(layer.fisher_info, np.tile(wanted, (2, 1)), rtol=0.05)
    np.testing.assert_array_equal(layer.star_weights, layer.get_weights())


def test_the_step_follows_the_gradient_of_the_penalty() -> None:
    """The returned penalty is equation 3, and a small step moves along its numerical gradient."""
    layer = _layer(n_inputs=2, n_neurons=1, ewc_lambda=4.0)
    _set(layer, [[0.5, 0.5]])
    layer.consolidate_task(np.sqrt([[[3.0, 0.5]]]))
    _set(layer, [[0.7, 0.4]])

    def penalty(w0: float, w1: float) -> float:
        return 4.0 / 2 * (3.0 * (w0 - 0.5) ** 2 + 0.5 * (w1 - 0.5) ** 2)

    step, h = 1e-6, 1e-4
    slope = [
        (penalty(0.7 + h, 0.4) - penalty(0.7 - h, 0.4)) / (2 * h),
        (penalty(0.7, 0.4 + h) - penalty(0.7, 0.4 - h)) / (2 * h),
    ]
    assert layer.apply_ewc_penalty(step_size=step) == pytest.approx(penalty(0.7, 0.4))
    np.testing.assert_allclose(
        (np.array([0.7, 0.4]) - layer.get_weights()[0]) / step, slope, rtol=1e-4
    )


def test_a_weight_that_no_task_needs_stays_free() -> None:
    """The protected weight goes back however large the step is, the other one keeps its new value."""
    layer = _layer(n_inputs=2, n_neurons=1)
    _set(layer, [[0.2, 0.2]])
    layer.consolidate_task(np.array([[[1.0, 0.0]]]))
    _set(layer, [[1.0, 0.9]])
    layer.apply_ewc_penalty(step_size=100.0)
    np.testing.assert_allclose(layer.get_weights(), [[0.2, 0.9]], atol=1e-12)


def test_the_pull_reaches_the_bits_the_layer_computes_with() -> None:
    """The weights are bitstreams; before, only the number beside them went back."""
    layer = _layer(n_inputs=2, n_neurons=1, length=4096)
    _set(layer, 0.1)
    layer.consolidate_task()
    _set(layer, 0.9)
    layer.apply_ewc_penalty(step_size=10.0)
    for synapse in layer.synapses[0]:
        assert synapse.effective_weight_probability() == pytest.approx(0.1, abs=0.03)


def test_two_tasks_are_protected_together() -> None:
    """The pull of the joined penalty equals the sum of the pulls of both."""
    layer = _layer(n_inputs=2, n_neurons=1)
    _set(layer, [[0.2, 0.6]])
    layer.consolidate_task(np.sqrt([[[3.0, 0.0]]]))
    _set(layer, [[0.8, 0.1]])
    layer.consolidate_task(np.sqrt([[[1.0, 0.0]]]))
    np.testing.assert_allclose(layer.fisher_info, [[4.0, 0.0]])
    for w in (0.1, 0.35, 0.9):
        both = 3.0 * (w - 0.2) + 1.0 * (w - 0.8)
        assert layer.fisher_info[0, 0] * (w - layer.star_weights[0, 0]) == pytest.approx(both)
    layer.apply_ewc_penalty(step_size=100.0)
    np.testing.assert_allclose(layer.get_weights(), [[0.35, 0.1]])


@pytest.mark.parametrize(
    ("gradients", "message"),
    [
        (np.ones((2, 3)), r"\(samples, 2, 3\)"),
        (np.ones((5, 3, 2)), r"\(samples, 2, 3\)"),
        (np.ones((0, 2, 3)), r"\(samples, 2, 3\)"),
        (np.full((1, 2, 3), np.nan), "finite"),
    ],
)
def test_gradients_that_do_not_fit_are_refused(gradients: np.ndarray, message: str) -> None:
    """A wrong gradient changes neither the importance nor the protected weights."""
    layer = _layer()
    with pytest.raises(ValueError, match=message):
        layer.consolidate_task(gradients)
    np.testing.assert_array_equal(layer.fisher_info, np.zeros((2, 3)))


def test_a_layer_without_inputs_can_be_consolidated() -> None:
    """Nothing to protect is no error."""
    layer = _layer(n_inputs=0, n_neurons=1)
    layer.consolidate_task()
    assert layer.star_weights.shape == (1, 0)
    assert layer.apply_ewc_penalty() == 0.0


def test_the_layer_still_learns() -> None:
    """An epoch gives the spikes of the learning layer it is built on."""
    spikes = _layer(n_inputs=2, n_neurons=1, length=8).run_epoch([0.2, 0.8])
    assert spikes.shape == (1, 8)


@pytest.mark.skipif(
    os.environ.get("SC_NEUROCORE_PERF") != "1",
    reason="Set SC_NEUROCORE_PERF=1 to enable perf checks.",
)
def test_ewc_perf_small() -> None:
    """Measure a small epoch with its consolidation."""
    layer = _layer(n_inputs=4, n_neurons=4, length=32)
    start = time.perf_counter()
    layer.run_epoch([0.1, 0.2, 0.3, 0.4])
    layer.consolidate_task()
    elapsed = time.perf_counter() - start
    assert_load_tolerant_throughput(
        label="EWC consolidation run",
        observed_per_second=1.0 / elapsed,
        strict_minimum_per_second=1.0 / 3.0,
    )
