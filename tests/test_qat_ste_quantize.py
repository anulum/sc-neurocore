# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestSteQuantize from former test_qat.py

"""Focused suite: TestSteQuantize from former test_qat.py."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.qat import QuantizedSNNLayer
from sc_neurocore.qat.quantize import _ste_quantize


def _exported(weights: list[float], bits: int) -> np.ndarray:
    """Return the weights that a layer of one neuron exports at the given width."""
    layer = QuantizedSNNLayer(n_inputs=len(weights), n_neurons=1, weight_bits=bits)
    layer.W = np.array([weights])
    exported: np.ndarray = layer.export_weights()[0]
    return exported


def test_eight_bits_keep_the_weights_within_half_a_step() -> None:
    """The step is the largest magnitude over 127, and no weight moves by more than half of it."""
    weights = [0.0, 0.5, -0.5, 1.0, -1.0]
    exported = _exported(weights, 8)
    assert np.abs(exported - weights).max() <= 0.5 / 127 + 1e-15
    np.testing.assert_allclose(exported * 127, np.round(exported * 127), atol=1e-12)


@pytest.mark.parametrize("bits", [2, 4, 8])
def test_the_exported_weights_lie_on_the_grid_of_their_width(bits: int) -> None:
    """Every weight is a whole number of steps, and the largest one takes the last level."""
    weights = np.random.default_rng(4).normal(size=400).tolist()
    exported = _exported(weights, bits)
    last = 2 ** (bits - 1) - 1
    levels = exported * last / np.abs(weights).max()
    np.testing.assert_allclose(levels, np.round(levels), atol=1e-9)
    assert np.abs(np.round(levels)).max() == last
    assert len(np.unique(exported)) <= 2 * last + 1


def test_a_layer_of_zeros_stays_at_zero() -> None:
    """A layer without a weight has no scale and exports zeros."""
    assert _exported([0.0, 0.0], 8).tolist() == [0.0, 0.0]


def test_the_asymmetric_grid_reaches_both_ends_of_its_range() -> None:
    """The grid between the smallest and the largest weight, which no layer asks for yet.

    The mode has no public caller, so the helper is called itself until the mode is
    offered or withdrawn.
    """
    weights = np.array([0.1, 0.5, 0.9, 1.3])
    quantised = _ste_quantize(weights, bits=4, symmetric=False)
    assert np.abs(quantised - weights).max() <= 0.5 * 1.2 / 15 + 1e-12
    assert (quantised.min(), quantised.max()) == pytest.approx((0.1, 1.3))
    bound = np.finfo(np.float64).max
    extreme = _ste_quantize(np.array([-bound, bound]), 1, symmetric=False)
    np.testing.assert_array_equal(extreme, [-bound, bound])
    assert _ste_quantize(np.empty((2, 0)), 1, symmetric=False).shape == (2, 0)
