# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Judging a network by the estimate of its layer sizes

"""A network without a compiled design is judged by its layer sizes and left as it is."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.optimizer import (
    fit_to_target,
    OptimizationResult,
)
from sc_neurocore.optimizer.resource_optimizer import (
    OptimizationStep,
)


class TestFitToTarget:
    """Fitting a network to an FPGA target."""

    def test_small_network_fits(self) -> None:
        """A small network fits without change."""
        layers = [(4, 2)]
        weights = [np.random.randn(2, 4) * 0.1]
        result = fit_to_target(layers, weights, target="artix7")
        assert isinstance(result, OptimizationResult)
        assert result.fits is True

    def test_ice40_may_need_optimization(self) -> None:
        """An iCE40 target gets a result for its target."""
        layers = [(64, 32), (32, 16)]
        weights = [np.random.randn(32, 64), np.random.randn(16, 32)]
        result = fit_to_target(layers, weights, target="ice40", initial_bitstream_length=256)
        assert isinstance(result, OptimizationResult)
        assert result.target == "ice40"

    def test_unknown_target_raises(self) -> None:
        """An unknown target is rejected."""
        with pytest.raises(ValueError, match="Unknown target"):
            fit_to_target([(4, 2)], [np.random.randn(2, 4)], target="nonexistent_fpga")

    def test_steps_recorded(self) -> None:
        """Optimisation steps are recorded."""
        layers = [(32, 16)]
        weights = [np.random.randn(16, 32)]
        result = fit_to_target(layers, weights, target="ice40", initial_bitstream_length=512)
        assert isinstance(result.steps, list)
        for step in result.steps:
            assert isinstance(step, OptimizationStep)

    def test_sparsity_range(self) -> None:
        """The final sparsity lies in [0, 1]."""
        layers = [(16, 8)]
        weights = [np.random.randn(8, 16)]
        result = fit_to_target(layers, weights, target="ice40")
        assert 0.0 <= result.final_sparsity <= 1.0

    def test_optimized_weights_returned(self) -> None:
        """The optimised weights keep their shapes."""
        layers = [(8, 4)]
        weights = [np.random.randn(4, 8)]
        result = fit_to_target(layers, weights, target="ecp5")
        assert len(result.optimized_weights) == 1
        assert result.optimized_weights[0].shape == (4, 8)

    @pytest.mark.parametrize("initial_length", [32, 256, 1024])
    def test_shape_only_over_budget_does_not_change_weights(self, initial_length: int) -> None:
        """The shape-only estimate cannot justify changing the caller's design."""
        layers = [(64, 32), (32, 16)]
        weights = [
            np.linspace(-0.25, 0.25, n_inputs * n_neurons).reshape(n_neurons, n_inputs)
            for n_inputs, n_neurons in layers
        ]
        before = [weight.copy() for weight in weights]
        result = fit_to_target(
            layers,
            weights,
            target="ice40",
            initial_bitstream_length=initial_length,
        )
        assert not result.fits
        assert result.final_luts is not None and result.final_luts > result.target_luts
        assert result.steps == []
        assert result.final_bitstream_length == initial_length
        for original, supplied, returned in zip(
            before, weights, result.optimized_weights, strict=True
        ):
            np.testing.assert_array_equal(supplied, original)
            np.testing.assert_array_equal(returned, original)
            assert not np.shares_memory(supplied, returned)

    def test_a_refusal_names_the_exceeded_budget(self) -> None:
        """Fifty neurons have look-up tables enough on an ECP5 and too few multipliers."""
        result = fit_to_target([(2, 50)], [np.zeros((50, 2))], target="ecp5")
        assert not result.fits
        assert result.final_luts is not None and result.final_luts < result.target_luts
        assert result.reason == (
            "The layer-size estimate exceeds the multiplier budget. Design left unchanged."
        )
