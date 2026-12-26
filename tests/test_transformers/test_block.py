# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for StochasticTransformerBlock forward behavior

"""Tests for StochasticTransformerBlock forward behavior."""

import os
import time

import numpy as np
import pytest

from sc_neurocore.transformers.block import StochasticTransformerBlock
from tests.performance_guard import assert_load_tolerant_throughput


def _perf_enabled() -> bool:
    return os.environ.get("SC_NEUROCORE_PERF") == "1"


def test_block_init_shapes() -> None:
    """FFN layers should match expected input/output sizes."""
    block = StochasticTransformerBlock(d_model=4, n_heads=1, length=16)
    assert len(block.attention_heads) == 1
    assert block.attention_heads[0].dim_k == 4
    assert block.ffn_1.n_inputs == 4
    assert block.ffn_1.n_neurons == 16
    assert block.ffn_2.n_inputs == 16
    assert block.ffn_2.n_neurons == 4


def test_block_initialises_all_attention_heads() -> None:
    """Multi-head blocks should allocate one attention primitive per head."""
    block = StochasticTransformerBlock(d_model=8, n_heads=4, length=16)
    assert len(block.attention_heads) == 4
    assert [head.dim_k for head in block.attention_heads] == [2, 2, 2, 2]


def test_block_rejects_invalid_head_partition() -> None:
    """Each head must receive an equal non-empty feature subspace."""
    with pytest.raises(ValueError, match="d_model must be divisible by n_heads"):
        StochasticTransformerBlock(d_model=6, n_heads=4, length=16)


def test_block_forward_shape_1d() -> None:
    """1D input should yield (d_model,) output."""
    block = StochasticTransformerBlock(d_model=4, n_heads=1, length=16)
    x = np.array([0.1, 0.2, 0.3, 0.4])
    out = block.forward(x)
    assert out.shape == (4,)


def test_block_forward_shape_2d_single_token() -> None:
    """2D single-token input should yield (1, d_model) output."""
    block = StochasticTransformerBlock(d_model=3, n_heads=1, length=16)
    x = np.array([[0.1, 0.2, 0.3]])
    out = block.forward(x)
    assert out.shape == (1, 3)


def test_block_forward_multi_token() -> None:
    """Multi-token inputs should produce (seq_len, d_model) output."""
    block = StochasticTransformerBlock(d_model=2, n_heads=1, length=16)
    x = np.array([[0.1, 0.2], [0.3, 0.4]])
    out = block.forward(x)
    assert out.shape == (2, 2)
    assert np.all(np.isfinite(out))


def _expected(block: StochasticTransformerBlock, x: np.ndarray) -> np.ndarray:
    """Compute the block with exact products from its weights, head by head."""
    size = x.shape[1] // block.n_heads
    attention = np.empty_like(x)
    for start in range(0, x.shape[1], size):
        part = x[:, start : start + size]
        scores = part @ part.T
        attention[:, start : start + size] = scores / scores.sum(axis=1, keepdims=True) @ part
    mixed = (x + attention) / 2
    hidden = mixed @ block.ffn_1.weights.T / x.shape[1]
    answer: np.ndarray = (mixed + hidden @ block.ffn_2.weights.T / (4 * x.shape[1])) / 2
    return answer


@pytest.mark.parametrize("heads", [1, 2, 4])
def test_block_follows_its_input(heads: int) -> None:
    """Three tokens give what exact arithmetic gives, within the noise of the streams."""
    np.random.seed(3)
    block = StochasticTransformerBlock(d_model=8, n_heads=heads, length=16384)
    x = np.random.default_rng(heads).random((3, 8))
    np.testing.assert_allclose(block.forward(x), _expected(block, x), atol=0.004)


def test_block_heads_see_neighbouring_channels_only() -> None:
    """Two heads and one head give different results, so the test above tells them apart."""
    x = np.random.default_rng(5).random((3, 8))
    np.random.seed(3)
    one = _expected(StochasticTransformerBlock(d_model=8, n_heads=1), x)
    np.random.seed(3)
    two = _expected(StochasticTransformerBlock(d_model=8, n_heads=2), x)
    assert np.abs(one - two).max() > 0.01


def test_blocks_can_follow_each_other() -> None:
    """The output stays in [0, 1] through three blocks, also at the upper limit."""
    for x in (np.ones((2, 8)), np.zeros((2, 8)), np.random.default_rng(7).random((2, 8))):
        for _ in range(3):
            x = StochasticTransformerBlock(d_model=8, n_heads=2, length=256).forward(x)
            assert x.shape == (2, 8)
            assert x.min() >= 0.0
            assert x.max() <= 1.0


def test_block_output_finite() -> None:
    """Output values should be finite."""
    block = StochasticTransformerBlock(d_model=4, n_heads=1, length=16)
    x = np.random.random(4)
    out = block.forward(x)
    assert np.all(np.isfinite(out))


def test_block_length_propagation() -> None:
    """Configured length should propagate to FFN layers."""
    block = StochasticTransformerBlock(d_model=4, n_heads=1, length=64)
    assert block.ffn_1.length == 64
    assert block.ffn_2.length == 64


def test_block_deterministic_with_seed() -> None:
    """Numpy seed should make outputs repeatable for same input."""
    x = np.array([0.2, 0.4, 0.6, 0.8])

    # Seed before creating block and running forward
    np.random.seed(123)
    block_a = StochasticTransformerBlock(d_model=4, n_heads=1, length=16)
    out_a = block_a.forward(x)

    # Seed again to reset random state completely
    np.random.seed(123)
    block_b = StochasticTransformerBlock(d_model=4, n_heads=1, length=16)
    out_b = block_b.forward(x)

    assert np.allclose(out_a, out_b)


def test_block_output_not_nan() -> None:
    """Output should not contain NaNs."""
    block = StochasticTransformerBlock(d_model=3, n_heads=1, length=16)
    x = np.array([0.1, 0.2, 0.3])
    out = block.forward(x)
    assert not np.isnan(out).any()


def test_block_forward_accepts_float_input() -> None:
    """Float input arrays should be accepted."""
    block = StochasticTransformerBlock(d_model=2, n_heads=1, length=16)
    x = np.array([0.5, 0.25], dtype=float)
    out = block.forward(x)
    assert out.shape == (2,)


@pytest.mark.skipif(not _perf_enabled(), reason="Set SC_NEUROCORE_PERF=1 to enable perf checks.")
def test_block_perf_small() -> None:
    """Benchmark a small block forward pass."""
    block = StochasticTransformerBlock(d_model=8, n_heads=1, length=32)
    x = np.random.random(8)
    start = time.perf_counter()
    _ = block.forward(x)
    elapsed = time.perf_counter() - start
    assert_load_tolerant_throughput(
        label="transformer block run",
        observed_per_second=1.0 / elapsed,
        strict_minimum_per_second=1.0 / 3.0,
    )
