# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestPruneStochastic from former test_compression_toolkit.py

"""Focused suite: TestPruneStochastic from former test_compression_toolkit.py."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore import VectorizedSCLayer
from sc_neurocore.compression import prune_stochastic


class TestPruneStochastic:
    """Stochastic weight pruning."""

    def test_near_zero_pruned(self) -> None:
        """Weights near 0 produce deterministic 0-bitstreams → pruned."""
        w = [np.array([[0.001, 0.5], [0.999, 0.01]])]
        pruned, report = prune_stochastic(w, bitstream_length=256, min_popcount_bits=1.0)
        # 0.001 → contribution = 0.001 * 256 = 0.256 < 1.0 → pruned
        # 0.01 → contribution = 0.01 * 256 = 2.56 > 1.0 → kept
        assert pruned[0][0, 0] == 0.0
        assert pruned[0][0, 1] == 0.5

    def test_a_weight_near_one_becomes_a_constant_one(self) -> None:
        """A stream of ones contributes most; the weight becomes 1 with its sign, never 0."""
        w = [np.array([[0.998, 0.5, -0.998, 1.0, -3.0]])]
        pruned, report = prune_stochastic(w, bitstream_length=256, min_popcount_bits=1.0)
        # (1 - 0.998) * 256 = 0.512 ones are added, fewer than one
        np.testing.assert_array_equal(pruned[0], [[1.0, 0.5, -1.0, 1.0, -1.0]])
        assert (report.constant_params, report.pruned_params, report.sparsity) == (4, 0, 0.0)
        assert report.remaining_params == 5

    @pytest.mark.parametrize("minimum", [0.0, 1.0, 40.0, 200.0])
    def test_no_weight_moves_by_as_many_ones_as_the_limit(self, minimum: float) -> None:
        """Every weight stays, or moves to the nearer constant by fewer ones than the limit."""
        weight = np.linspace(-1.0, 1.0, 401)
        pruned, _ = prune_stochastic([weight], bitstream_length=256, min_popcount_bits=minimum)
        moved = np.abs(pruned[0] - weight) * 256
        assert np.all((moved == 0) | (moved < minimum))
        assert np.all(moved <= 128)

    def test_the_layer_keeps_its_output(self) -> None:
        """The sum of a bitstream layer stays the same up to the noise of its streams."""
        w = np.array([[1.0, 0.999, 0.5, 0.001]])
        pruned, _ = prune_stochastic([w], bitstream_length=256)
        before, after = (
            VectorizedSCLayer.from_exported_weights({"weight": m}, length=4096, seed=1).forward(
                np.full(4, 0.8)
            )[0]
            for m in (w, pruned[0])
        )
        assert before == pytest.approx(2.0, abs=0.05)
        assert after == pytest.approx(before, abs=0.05)

    def test_half_weight_never_pruned(self) -> None:
        """Weight 0.5 has maximum entropy → always kept."""
        w = [np.array([[0.5]])]
        pruned, report = prune_stochastic(w, bitstream_length=256, min_popcount_bits=1.0)
        # 0.5 → min(0.5, 0.5) * 256 = 128 >> 1.0 → kept
        assert pruned[0][0, 0] == 0.5
        assert report.pruned_params == 0

    def test_sparsity_increases_with_threshold(self) -> None:
        """A higher threshold never lowers sparsity."""
        rng = np.random.RandomState(42)
        w = [rng.uniform(0, 1, (20, 20))]
        _, r1 = prune_stochastic(w, bitstream_length=256, min_popcount_bits=1.0)
        _, r2 = prune_stochastic(w, bitstream_length=256, min_popcount_bits=10.0)
        assert r2.sparsity >= r1.sparsity

    def test_longer_bitstream_less_pruning(self) -> None:
        """Longer bitstreams → higher contribution → less pruning."""
        w = [np.array([[0.01, 0.5]])]
        _, r_short = prune_stochastic(w, bitstream_length=64, min_popcount_bits=1.0)
        _, r_long = prune_stochastic(w, bitstream_length=1024, min_popcount_bits=1.0)
        assert r_long.sparsity <= r_short.sparsity

    def test_does_not_modify_original(self) -> None:
        """Pruning leaves the original weights unchanged."""
        w = [np.array([[0.001, 0.5]])]
        original = w[0].copy()
        prune_stochastic(w, bitstream_length=256, min_popcount_bits=1.0)
        np.testing.assert_array_equal(w[0], original)

    def test_report_fields(self) -> None:
        """The report counts pruned and remaining parameters."""
        w = [np.array([[0.001, 0.5, 0.999]])]
        _, report = prune_stochastic(w, bitstream_length=256, min_popcount_bits=1.0)
        assert report.original_params == 3
        assert (report.pruned_params, report.constant_params) == (1, 1)
        assert report.remaining_params == report.original_params - report.pruned_params
        assert 0.0 <= report.sparsity <= 1.0
