# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the watermark in a layer's weights

"""The watermark is written into a layer of the library and read back from it."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.layers.predictive_coding import PredictiveCodingSCLayer
from sc_neurocore.layers.vectorized_layer import VectorizedSCLayer
from sc_neurocore.security.watermark import WatermarkInjector

TRIGGER = np.array([1.0, 0.0, 1.0, 0.0, 1.0])
TARGET = 3


def make_layer() -> VectorizedSCLayer:
    """Return a dense layer of ten neurons with five inputs and repeatable weights."""
    return VectorizedSCLayer(n_inputs=5, n_neurons=10, length=256, use_gpu=False, seed=11)


class TestWatermarkInjector:
    """Writing a watermark into the weights of a neuron and measuring it."""

    def test_the_trigger_becomes_the_weights_of_the_neuron(self) -> None:
        """The row of the chosen neuron equals the trigger afterwards."""
        layer = make_layer()
        assert not np.array_equal(layer.weights[TARGET], TRIGGER)

        WatermarkInjector.inject_backdoor(layer, TRIGGER, TARGET)

        assert np.array_equal(layer.weights[TARGET], TRIGGER)

    def test_the_layer_computes_with_the_watermark_at_once(self) -> None:
        """The packed bits are renewed, so the neuron answers its trigger with the largest value."""
        layer = make_layer()
        before = layer.forward(TRIGGER)[TARGET]

        WatermarkInjector.inject_backdoor(layer, TRIGGER, TARGET)

        assert before < TRIGGER.sum()
        assert layer.forward(TRIGGER)[TARGET] == TRIGGER.sum()

    def test_a_layer_that_packs_no_bits_is_marked_too(self) -> None:
        """The predictive layer reads its weights directly, so there is nothing to renew."""
        layer = PredictiveCodingSCLayer(n_inputs=5, n_neurons=10, seed=11)
        WatermarkInjector.inject_backdoor(layer, TRIGGER, TARGET)
        assert WatermarkInjector.verify_watermark(layer, TRIGGER, TARGET) == pytest.approx(0.6)

    def test_a_layer_without_dense_weights_is_refused(self) -> None:
        """A sparse layer keeps its weights in another form, which this function cannot mark."""
        pytest.importorskip("scipy")
        layer = VectorizedSCLayer(n_inputs=5, n_neurons=10, length=64, use_gpu=False, sparse=True)
        with pytest.raises(ValueError, match="no weights"):
            WatermarkInjector.inject_backdoor(layer, TRIGGER, 0)

    def test_a_trigger_of_another_length_is_refused(self) -> None:
        """The trigger needs one value for each input, and a refused one changes nothing."""
        layer = make_layer()
        weights = layer.weights.copy()
        with pytest.raises(ValueError, match="shape mismatch"):
            WatermarkInjector.inject_backdoor(layer, TRIGGER[:3], 0)
        assert np.array_equal(layer.weights, weights)

    def test_the_marked_neuron_reaches_the_mean_of_the_trigger(self) -> None:
        """Ones meet ones, so the activation is the share of ones in the trigger."""
        layer = make_layer()
        WatermarkInjector.inject_backdoor(layer, TRIGGER, TARGET)
        activation = WatermarkInjector.verify_watermark(layer, TRIGGER, TARGET)
        assert activation == pytest.approx(0.6)

    def test_an_unmarked_neuron_shows_the_mean_of_its_weights(self) -> None:
        """A trigger of ones reads the weights as they are, which stay below one."""
        layer = make_layer()
        activation = WatermarkInjector.verify_watermark(layer, np.ones(5), 5)
        assert activation == pytest.approx(layer.weights[5].mean())
        assert activation < 1.0

    def test_the_other_neurons_keep_their_weights(self) -> None:
        """Only the row of the chosen neuron changes."""
        layer = make_layer()
        weights = layer.weights.copy()
        WatermarkInjector.inject_backdoor(layer, TRIGGER, TARGET)
        others = np.arange(10) != TARGET
        assert np.array_equal(layer.weights[others], weights[others])
