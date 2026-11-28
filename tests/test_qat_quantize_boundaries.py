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
    _ste_quantize,
    QuantizedSNNLayer,
    TernaryWeights,
    quantize_aware_train_step,
)


def test_one_bit_quantisation_has_two_symmetric_levels() -> None:
    """One-bit weights use signed extrema, with the zero tie assigned positively."""
    np.testing.assert_array_equal(
        _ste_quantize(np.array([-2.0, -0.1, 0.0, 0.1, 2.0]), 1), [-2.0, -2.0, 2.0, 2.0, 2.0]
    )
    np.testing.assert_array_equal(_ste_quantize(np.zeros(3), 1), np.zeros(3))


@pytest.mark.parametrize("symmetric", [False, True])
def test_empty_weights_preserve_shape(symmetric: bool) -> None:
    """An empty tensor has no extrema and returns an independent empty result."""
    x = np.empty((2, 0))
    q = _ste_quantize(x, 1, symmetric)
    assert q.shape == x.shape and not np.shares_memory(x, q)


@pytest.mark.parametrize("bits", [0, -1, True, 2.0, float("nan"), float("inf")])
def test_invalid_bit_widths_are_rejected(bits: Any) -> None:
    """Widths must be positive integers, excluding booleans and fractional inputs."""
    with pytest.raises(ValueError, match="bits"):
        _ste_quantize(np.ones(2), bits)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_non_finite_weights_are_rejected(value: float) -> None:
    """Undefined extrema cannot silently propagate through the quantiser."""
    with pytest.raises(ValueError, match="finite"):
        _ste_quantize(np.array([value]), 8)


def test_high_precision_and_extreme_finite_ranges_are_safe() -> None:
    """Beyond-mantissa grids are identity, while extreme asymmetric endpoints stay finite."""
    x = np.array([-1.0, 0.2, 1.0])
    np.testing.assert_array_equal(_ste_quantize(x, 2000), x)
    bound = np.finfo(np.float64).max
    np.testing.assert_array_equal(
        _ste_quantize(np.array([-bound, bound]), 1, False), [-bound, bound]
    )
    assert np.isfinite(_ste_quantize(np.ones(2), cast(int, np.int64(8)), False)).all()


def test_layer_training_export_and_reset_remain_usable() -> None:
    """The one-bit layer supports forward learning, export and explicit state reset."""
    layer = QuantizedSNNLayer(2, 1, weight_bits=1)
    result = quantize_aware_train_step(layer, np.ones(2), np.zeros(1))
    assert np.isfinite(cast(float, result["loss"]))
    assert layer.export_weights().shape == (1, 2)
    layer.reset()
    np.testing.assert_array_equal(layer._v, [0.0])
    assert TernaryWeights().sparsity(np.zeros(3)) == 1.0
