# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestAssignLengths from former test_adaptive_precision.py

"""Focused suite: TestAssignLengths from former test_adaptive_precision.py."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.compiler.adaptive_precision import (
    assign_lengths,
    LayerPrecision,
)


class TestAssignLengths:
    """Layer-level bitstream-length assignment checks."""

    def test_hoeffding_produces_assignments(self) -> None:
        """Hoeffding planning returns one assignment per layer."""
        weights = [np.random.randn(4, 2), np.random.randn(3, 4)]
        with pytest.warns(RuntimeWarning, match="is too short for the epsilon"):
            result = assign_lengths(weights, method="hoeffding")
        assert len(result) == 2
        assert all(isinstance(r, LayerPrecision) for r in result)

    def test_assignments_respect_bounds(self) -> None:
        """Assigned lengths stay inside caller-provided bounds."""
        weights = [np.random.randn(4, 2)]
        with pytest.warns(RuntimeWarning, match="is too short for the epsilon"):
            result = assign_lengths(weights, min_length=64, max_length=512)
        assert all(64 <= r.bitstream_length <= 512 for r in result)

    def test_a_target_within_the_limit_gets_the_bits_that_it_needs(self) -> None:
        """Four inputs share the error 0.002: 1,844,440 bits, and one input needs 461,110."""
        weights = [np.ones((2, 4)), np.ones(3)]
        four, one = assign_lengths(weights, target_error=0.002, max_length=2**21)
        assert (four.bitstream_length, one.bitstream_length) == (2**21, 2**19)

    def test_a_target_beyond_the_limit_is_reported_for_the_limit_of_the_caller(self) -> None:
        """The stream is cut to the limit, and the warning names that limit and its error."""
        with pytest.warns(RuntimeWarning, match="max_length=1024 is .* 1024 bits is 0.0424"):
            [row] = assign_lengths([np.ones(3)], target_error=0.01, max_length=1024)
        assert row.bitstream_length == 1024

    @pytest.mark.parametrize("method", ["hoeffding", "sensitivity"])
    @pytest.mark.filterwarnings("ignore:max_length=512:RuntimeWarning")
    def test_limits_that_are_no_powers_of_two_are_kept(self, method: str) -> None:
        """Between 100 and 1000 lie the lengths 128, 256 and 512, and a target may need less."""
        weights = [np.ones((2, 4)), np.full((2, 4), 1e-6)]
        rows = assign_lengths(
            weights, min_length=100, max_length=1000, target_error=0.3, method=method
        )
        assert {row.bitstream_length for row in rows} <= {128, 256, 512}
        assert rows[1].bitstream_length == 128

    def test_limits_without_a_power_of_two_between_them_are_refused(self) -> None:
        """No stream length fits, so none is invented."""
        with pytest.raises(ValueError, match="no power of two lies between 65 and 127"):
            assign_lengths([np.ones(3)], min_length=65, max_length=127)

    def test_a_short_stream_is_given_when_it_is_enough(self) -> None:
        """The lower limit of the caller holds, not the 64 bits of the helper."""
        [row] = assign_lengths([np.ones(3)], min_length=8, target_error=0.4)
        assert row.bitstream_length == 16

    def test_lengths_are_power_of_two(self) -> None:
        """Assigned bitstream lengths are powers of two."""
        weights = [np.random.randn(8, 4), np.random.randn(4, 8)]
        with pytest.warns(RuntimeWarning, match="is too short for the epsilon"):
            result = assign_lengths(weights, method="hoeffding")
        for r in result:
            L = r.bitstream_length
            assert L & (L - 1) == 0, f"L={L} is not a power of 2"

    def test_relaxed_target_gives_shorter_lengths(self) -> None:
        """Relaxed error targets do not require longer bitstreams."""
        weights = [np.random.randn(4, 2)]
        with pytest.warns(RuntimeWarning, match="is too short for the epsilon"):
            tight = assign_lengths(weights, target_error=0.01, max_length=4096)
        relaxed = assign_lengths(weights, target_error=0.2, max_length=4096)
        assert relaxed[0].bitstream_length <= tight[0].bitstream_length

    def test_custom_layer_names(self) -> None:
        """Custom layer names propagate into assignments."""
        weights = [np.random.randn(4, 2)]
        with pytest.warns(RuntimeWarning, match="is too short for the epsilon"):
            result = assign_lengths(weights, layer_names=["my_layer"])
        assert result[0].name == "my_layer"

    def test_sensitivity_path_defaults_budget_to_full_width(self) -> None:
        """Non-Hoeffding planning defaults to a full-width total budget."""
        # A non-Hoeffding method follows the sensitivity-proportional branch;
        # with no explicit budget it defaults to max_length * n_layers and still
        # produces one bounded assignment per layer.
        weights = [np.random.randn(4, 2), np.random.randn(3, 4)]
        result = assign_lengths(weights, method="proportional", max_length=512)
        assert len(result) == 2
        assert all(r.bitstream_length <= 512 for r in result)
        assert all(r.sensitivity >= 0.0 for r in result)

    def test_default_layer_names(self) -> None:
        """Default layer names are deterministic."""
        weights = [np.random.randn(4, 2), np.random.randn(3, 4)]
        with pytest.warns(RuntimeWarning, match="is too short for the epsilon"):
            result = assign_lengths(weights)
        assert result[0].name == "layer_0"
        assert result[1].name == "layer_1"

    def test_sensitivity_method(self) -> None:
        """Sensitivity planning returns non-negative sensitivity scores."""
        weights = [np.random.randn(4, 2), np.random.randn(3, 4)]
        result = assign_lengths(weights, method="sensitivity", total_budget=2048)
        assert len(result) == 2
        assert all(r.sensitivity >= 0 for r in result)
