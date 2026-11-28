# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Hybrid linear-attention model contracts

"""Module-specific behavioural contracts for ``HybridLinearAttentionNeuron``."""

from __future__ import annotations

import math
from typing import Any

import pytest
from sc_neurocore.neurons.models.hybrid_linear_attention import HybridLinearAttentionNeuron


class TestHybridLinearAttentionNeuron:
    """Behavioural contracts for ``HybridLinearAttentionNeuron``."""

    @pytest.fixture()
    def neuron(self) -> HybridLinearAttentionNeuron:
        """Construct a default 16-dimensional hybrid linear-attention neuron."""
        return HybridLinearAttentionNeuron(dim=16)

    def test_defaults(self, neuron: HybridLinearAttentionNeuron) -> None:
        """Default constructor parameters match the documented specification."""
        assert neuron.dim == 16
        assert neuron.lambda_decay == 0.95
        assert neuron.window_size == 16

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"dim": 0},
            {"dim": 1.5},
            {"lambda_decay": -0.01},
            {"lambda_decay": 1.01},
            {"lambda_decay": float("nan")},
            {"window_size": 0},
            {"window_size": 2.5},
            {"dt": 0.0},
            {"v": float("inf")},
            {"_state_kv": [0.0, float("nan")]},
            {"_window_buf": [0.0, float("inf")]},
        ],
    )
    def test_rejects_non_physical_attention_parameters(self, kwargs: dict[str, Any]) -> None:
        """Hybrid attention state must be finite, bounded, and dimensionally valid."""
        with pytest.raises(ValueError):
            HybridLinearAttentionNeuron(**kwargs)

    @pytest.mark.parametrize(
        ("query", "key", "value"),
        [(float("nan"), 0.0, 0.0), (0.0, float("inf"), 0.0), (0.0, 0.0, float("nan"))],
    )
    def test_rejects_non_finite_qkv_drive(self, query: float, key: float, value: float) -> None:
        """Attention update must fail closed on non-finite projections."""
        with pytest.raises(ValueError, match="query, key, and value"):
            HybridLinearAttentionNeuron().step_qkv(query, key, value)

    def test_step_qkv_returns_float(self, neuron: HybridLinearAttentionNeuron) -> None:
        """Explicit QKV stepping returns a finite floating-point membrane value."""
        out = neuron.step_qkv(1.0, 0.5, 2.0)
        assert isinstance(out, float)
        assert math.isfinite(out)

    def test_step_returns_binary(self, neuron: HybridLinearAttentionNeuron) -> None:
        """Scalar stepping emits a binary spike indicator."""
        s = neuron.step(0.5)
        assert s in (0, 1)

    def test_phi_feature_map(self, neuron: HybridLinearAttentionNeuron) -> None:
        """phi(x) = elu(x) + 1: positive -> x+1, negative -> exp(x)."""
        assert neuron._phi(2.0) == 3.0
        assert abs(neuron._phi(-1.0) - math.exp(-1.0)) < 1e-10
        assert neuron._phi(0.0) == 1.0  # boundary

    def test_recurrent_state_decays(self, neuron: HybridLinearAttentionNeuron) -> None:
        """Lambda decay: state_kv *= lambda each step."""
        neuron.step_qkv(1.0, 1.0, 10.0)
        first_v = neuron.v
        # Feed zeros — state decays.
        for _ in range(50):
            neuron.step_qkv(0.01, 0.01, 0.0)
        assert abs(neuron.v) < abs(first_v)

    def test_window_buffer_averaging(self, neuron: HybridLinearAttentionNeuron) -> None:
        """Local attention equals the exact sliding window average and evicts oldest entries."""
        expected_global = 0.0
        for i in range(16):
            out = neuron.step_qkv(0.0, 0.0, float(i))
            expected_global = expected_global * neuron.lambda_decay + float(i)
        assert neuron._window_buf == [float(i) for i in range(16)]
        local_mean = sum(neuron._window_buf) / neuron.window_size
        assert local_mean == pytest.approx(7.5)
        assert out == pytest.approx(0.5 * expected_global + 0.5 * local_mean)
        assert neuron.v == pytest.approx(out)

        # Next value overwrites slot 0 (value 0.0 -> 16.0), shifting the window mean by +1.0.
        out_next = neuron.step_qkv(0.0, 0.0, 16.0)
        expected_global = expected_global * neuron.lambda_decay + 16.0
        assert neuron._window_buf[0] == 16.0
        assert sum(neuron._window_buf) / neuron.window_size == pytest.approx(8.5)
        assert out_next == pytest.approx(0.5 * expected_global + 0.5 * 8.5)

    def test_reset(self, neuron: HybridLinearAttentionNeuron) -> None:
        """Resetting clears membrane potential, KV state, and sliding window."""
        for _ in range(20):
            neuron.step(2.0)
        neuron.reset()
        assert neuron.v == 0.0
        assert all(s == 0.0 for s in neuron._state_kv)
        assert all(w == 0.0 for w in neuron._window_buf)

    def test_different_dims(self) -> None:
        """Different KV state dimensions initialise and produce exact analytical first-step outputs."""
        for dim in [4, 32, 64]:
            n = HybridLinearAttentionNeuron(dim=dim)
            assert len(n._state_kv) == dim
            out = n.step_qkv(1.0, 1.0, 1.0)
            # phi(1.0) = 2.0 -> global = 2.0 * (2.0 * 1.0) = 4.0, local = 1.0 / window_size
            expected = 0.5 * 4.0 + 0.5 * (1.0 / n.window_size)
            assert out == pytest.approx(expected)
            assert n.v == pytest.approx(expected)
