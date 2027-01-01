# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestSpikeDrivenAttention from former test_spikformer.py

"""Focused suite: TestSpikeDrivenAttention from former test_spikformer.py."""

from __future__ import annotations

import numpy as np
import pytest
from sc_neurocore.transformers.spikformer import (
    SpikeDrivenAttention,
)


class TestSpikeDrivenAttention:
    """Multiplication-free spike-driven self-attention."""

    def test_basic_forward(self) -> None:
        """Attention keeps the token and feature shape."""
        ssa = SpikeDrivenAttention(embed_dim=16, num_heads=1, T=4)
        x = np.random.rand(5, 16)  # 5 tokens, 16 dims
        out = ssa.forward(x)
        assert out.shape == (5, 16)

    def test_single_token(self) -> None:
        """A single token keeps its feature width."""
        ssa = SpikeDrivenAttention(embed_dim=8, T=4)
        x = np.random.rand(8)
        out = ssa.forward(x)
        assert out.shape == (8,)

    def test_zero_multiplications(self) -> None:
        """Attention performs no multiplications."""
        ssa = SpikeDrivenAttention(embed_dim=16)
        assert ssa.num_multiply_ops == 0

    def test_output_finite(self) -> None:
        """The attention output is finite."""
        ssa = SpikeDrivenAttention(embed_dim=32, T=8)
        x = np.random.rand(10, 32)
        out = ssa.forward(x)
        assert np.all(np.isfinite(out))

    def test_different_timesteps(self) -> None:
        """The time-step count does not change the output shape."""
        ssa4 = SpikeDrivenAttention(embed_dim=8, T=4)
        ssa16 = SpikeDrivenAttention(embed_dim=8, T=16)
        x = np.random.rand(3, 8)
        out4 = ssa4.forward(x)
        out16 = ssa16.forward(x)
        # Both produce valid output, different T changes precision
        assert out4.shape == out16.shape

    def test_multi_head(self) -> None:
        """Several heads split the feature width."""
        ssa = SpikeDrivenAttention(embed_dim=16, num_heads=4, T=4)
        assert ssa.head_dim == 4
        x = np.random.rand(6, 16)
        out = ssa.forward(x)
        assert out.shape == (6, 16)

    def test_threshold_low_more_spikes(self) -> None:
        """A low threshold still keeps the output shape."""
        ssa = SpikeDrivenAttention(embed_dim=8, T=16, threshold=0.01)
        x = np.random.rand(4, 8)
        out = ssa.forward(x)
        # Very low threshold should produce non-zero output from spike activity
        assert out.shape == (4, 8)

    def test_every_head_attends_with_its_own_part(self) -> None:
        """Four heads are four small attentions side by side, before the output projection."""
        rng = np.random.default_rng(4)
        x = rng.random((6, 16)) * 4.0
        whole = SpikeDrivenAttention(embed_dim=16, num_heads=4, T=8)
        whole.W_out = np.eye(16)
        outputs = []
        for head in range(4):
            part = SpikeDrivenAttention(embed_dim=16, T=8)
            columns = slice(4 * head, 4 * head + 4)
            for name in ("W_q", "W_k", "W_v"):
                weights = np.zeros((16, 16))
                weights[:, columns] = getattr(whole, name)[:, columns]
                setattr(part, name, weights)
            part.W_out = np.eye(16)
            # One head divides by the root of 16 dimensions, each of four by the root of 4.
            outputs.append(2.0 * part.forward(x)[:, columns])
        result = whole.forward(x)
        np.testing.assert_allclose(result, np.hstack(outputs), rtol=1e-12)
        assert not np.allclose(result, 0.0)
        one_head = SpikeDrivenAttention(embed_dim=16, num_heads=1, T=8)
        one_head.W_out = np.eye(16)
        assert not np.allclose(result, one_head.forward(x))

    def test_spikes_of_an_integer_type_are_accepted(self) -> None:
        """Binary input gives the same as the same numbers in floating point."""
        spikes = np.random.default_rng(2).integers(0, 2, (5, 8), dtype=np.int8)
        attention = SpikeDrivenAttention(embed_dim=8, num_heads=2)
        np.testing.assert_array_equal(
            attention.forward(spikes), attention.forward(spikes.astype(np.float64))
        )

    @pytest.mark.parametrize(("heads", "steps"), [(3, 8), (0, 8), (2, 0)])
    def test_heads_that_do_not_fit_are_refused(self, heads: int, steps: int) -> None:
        """A head needs a whole number of dimensions, and a run at least one timestep."""
        with pytest.raises(ValueError, match="num_heads must divide|T must be positive"):
            SpikeDrivenAttention(embed_dim=16, num_heads=heads, T=steps)
