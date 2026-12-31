# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Numerical boundaries and bounded memory

"""Check numerical boundaries of NumPy weight quantisation."""

from __future__ import annotations
from typing import Any, cast
import numpy as np
import pytest
from sc_neurocore.qat.quantize import (
    QuantizedSNNLayer,
    TernaryWeights,
    quantize_aware_train_step,
)


def _exported(weights: np.ndarray[Any, Any], bits: Any) -> np.ndarray[Any, Any]:
    """Return the weights that a layer of one neuron exports at the given width."""
    layer = QuantizedSNNLayer(n_inputs=1, n_neurons=1, weight_bits=bits)
    layer.W = weights.reshape(1, -1)
    exported: np.ndarray[Any, Any] = layer.export_weights()[0]
    return exported


def test_one_bit_quantisation_has_two_symmetric_levels() -> None:
    """One-bit weights use signed extrema, with the zero tie assigned positively."""
    np.testing.assert_array_equal(
        _exported(np.array([-2.0, -0.1, 0.0, 0.1, 2.0]), 1), [-2.0, -2.0, 2.0, 2.0, 2.0]
    )
    np.testing.assert_array_equal(_exported(np.zeros(3), 1), np.zeros(3))


def test_empty_weights_preserve_shape() -> None:
    """A layer without inputs exports weights of its own shape that hold nothing."""
    layer = QuantizedSNNLayer(n_inputs=1, n_neurons=2, weight_bits=1)
    layer.W = np.empty((2, 0))
    exported = layer.export_weights()
    assert exported.shape == (2, 0) and exported is not layer.W


@pytest.mark.parametrize("bits", [0, -1, True, 2.0, float("nan"), float("inf")])
def test_invalid_bit_widths_are_rejected(bits: Any) -> None:
    """Widths must be positive integers, excluding booleans and fractional inputs."""
    with pytest.raises(ValueError, match="bits must be a positive integer"):
        _exported(np.ones(2), bits)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_non_finite_weights_are_rejected(value: float) -> None:
    """Undefined extrema cannot silently propagate through the quantiser."""
    layer = QuantizedSNNLayer(n_inputs=1, n_neurons=1)
    layer.W = np.array([[value]])
    with pytest.raises(ValueError, match="weights must be finite"):
        layer.export_weights()
    with pytest.raises(ValueError, match="weights must be finite"):
        layer.forward(np.ones(1))


def test_high_precision_and_extreme_finite_ranges_are_safe() -> None:
    """A grid beyond the mantissa leaves the weights, and the largest numbers stay finite."""
    x = np.array([-1.0, 0.2, 1.0])
    np.testing.assert_array_equal(_exported(x, 2000), x)
    bound = np.finfo(np.float64).max
    np.testing.assert_array_equal(_exported(np.array([-bound, bound]), 1), [-bound, bound])
    np.testing.assert_allclose(_exported(np.ones(2), np.int64(8)), np.ones(2))


def test_layer_training_export_and_reset_remain_usable() -> None:
    """The one-bit layer supports forward learning, export and explicit state reset."""
    layer = QuantizedSNNLayer(2, 1, weight_bits=1)
    result = quantize_aware_train_step(layer, np.ones(2), np.zeros(1))
    assert np.isfinite(cast(float, result["loss"]))
    assert layer.export_weights().shape == (1, 2)
    layer.threshold = 0.2
    one_input = np.array([1.0, 0.0])
    first = [float(layer.forward(one_input)[0]) for _ in range(40)]
    assert 0 < sum(first) < 40
    layer.reset()
    assert [float(layer.forward(one_input)[0]) for _ in range(40)] == first
    assert TernaryWeights().sparsity(np.zeros(3)) == 1.0
