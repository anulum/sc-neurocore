# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for hardware-aware SC layer

"""Tests for HardwareAwareSCLayer with defect injection."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.layers.hardware_aware import HardwareAwareSCLayer


def test_forward_gives_one_value_per_neuron() -> None:
    """The layer answers with as many values as it has neurons."""
    layer = HardwareAwareSCLayer(n_inputs=4, n_neurons=3, length=64)
    assert layer.forward([0.3, 0.5, 0.7, 0.2]).shape == (3,)


def test_some_synapses_are_stuck() -> None:
    """A stuck rate above zero gives stuck synapses that show 0 or 1."""
    layer = HardwareAwareSCLayer(n_inputs=10, n_neurons=10, stuck_rate=0.1)
    assert layer.n_stuck > 0
    assert layer.stuck_fraction == layer.n_stuck / 100
    assert set(np.unique(layer.weights[layer.stuck_mask])) <= {0.0, 1.0}


def test_no_synapse_is_stuck_at_a_rate_of_zero() -> None:
    """A stuck rate of zero gives no stuck synapse."""
    assert HardwareAwareSCLayer(n_inputs=4, n_neurons=3, stuck_rate=0.0).n_stuck == 0


def test_an_update_leaves_stuck_weights_alone() -> None:
    """A stuck synapse shows the same value after an update, the others follow the gradient."""
    layer = HardwareAwareSCLayer(n_inputs=6, n_neurons=5, stuck_rate=0.3, seed=42)
    before = layer.weights.copy()
    layer.update_weights(np.full((5, 6), 0.5), lr=0.1)
    np.testing.assert_array_equal(layer.weights[layer.stuck_mask], before[layer.stuck_mask])
    assert np.all(layer.weights[~layer.stuck_mask] <= before[~layer.stuck_mask])
    assert not np.allclose(layer.weights, before)


@pytest.mark.parametrize("size", [100.0, -100.0])
def test_weights_stay_between_zero_and_one(size: float) -> None:
    """Even a very large gradient leaves every weight between 0 and 1."""
    layer = HardwareAwareSCLayer(n_inputs=4, n_neurons=3, stuck_rate=0.0)
    layer.update_weights(np.full((3, 4), size), lr=1.0)
    assert np.all(layer.weights >= 0.0)
    assert np.all(layer.weights <= 1.0)


def test_the_error_of_a_device_does_not_grow_with_the_number_of_updates() -> None:
    """Updates with a gradient of zero change no weight, however many there are."""
    layer = HardwareAwareSCLayer(n_inputs=8, n_neurons=4, stuck_rate=0.1, variability=0.05)
    before = layer.weights.copy()
    for _ in range(50):
        layer.update_weights(np.zeros((4, 8)))
    np.testing.assert_array_equal(layer.weights, before)


def test_devices_without_variability_show_the_step_exactly() -> None:
    """Without device errors and defects a weight moves by the learning rate times the gradient."""
    layer = HardwareAwareSCLayer(n_inputs=4, n_neurons=3, stuck_rate=0.0, variability=0.0)
    before = layer.weights.copy()
    gradient = np.linspace(-1.0, 1.0, 12).reshape(3, 4)
    layer.update_weights(gradient, lr=0.1)
    np.testing.assert_allclose(layer.weights, np.clip(before - 0.1 * gradient, 0.0, 1.0))


def test_healthy_synapses_make_up_for_stuck_ones() -> None:
    """Gradient descent reaches the target although some synapses never move."""
    layer = HardwareAwareSCLayer(n_inputs=8, n_neurons=4, length=4096, stuck_rate=0.1, seed=42)
    inputs, target = np.full(8, 0.5), np.full(4, 2.0)
    for _ in range(100):
        layer.update_weights(np.outer(layer.forward(inputs) - target, inputs), lr=0.1)
    np.testing.assert_allclose(layer.weights @ inputs, target, atol=0.05)
