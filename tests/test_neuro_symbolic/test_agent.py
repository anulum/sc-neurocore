# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for high-level neuro-symbolic agent API

"""Tests for the hybrid predictive-coding agent wrapper."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sc_neurocore.neuro_symbolic import (
    NeuroSymbolicPredictiveAgent,
    PredictiveAgentConfig,
    build_sc_error_signature,
)


def test_sc_error_signature_uses_xor_and_popcount() -> None:
    """The signature counts the values whose signs differ."""
    signature = build_sc_error_signature(
        np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float32),
        np.array([1.0, 1.0, -1.0, -1.0], dtype=np.float32),
    )

    assert signature.xor_bits == (0, 1, 1, 0)
    assert signature.popcount == 2
    assert signature.normalised_popcount == 0.5
    assert signature.mean_abs_error == 1.0


def test_sc_error_signature_rejects_mismatched_shapes() -> None:
    """An observation and a prediction of other lengths are refused."""
    with pytest.raises(ValueError, match="matching shapes"):
        build_sc_error_signature([1.0, -1.0], [1.0])


def test_sc_error_signature_rejects_multi_dimensional_inputs() -> None:
    """Two tables have no bitstream to compare."""
    with pytest.raises(ValueError, match="must be one-dimensional"):
        build_sc_error_signature(
            np.zeros((2, 2), dtype=np.float32),
            np.zeros((2, 2), dtype=np.float32),
        )


def test_agent_rejects_multi_dimensional_observation() -> None:
    """The agent refuses a table as an observation."""
    agent = NeuroSymbolicPredictiveAgent(
        PredictiveAgentConfig(input_dim=2, hidden_dim=1, lr=0.01, precision=1.0)
    )

    with pytest.raises(ValueError, match="observation must be one-dimensional"):
        agent.observe(np.zeros((2, 2), dtype=np.float32))


def test_agent_observe_returns_symbols_trace_and_signature() -> None:
    """One observation gives prediction, error, scores and a complete trace."""
    agent = NeuroSymbolicPredictiveAgent(
        PredictiveAgentConfig(
            input_dim=4,
            hidden_dim=2,
            symbols=("left", "right", "rest"),
            seed=7,
        )
    )

    result = agent.observe(np.array([0.25, -0.2, 0.1, -0.1], dtype=np.float32), top_k=2)

    assert agent.num_symbols == 3
    assert result.prediction.shape == (4,)
    assert result.error.shape == (4,)
    assert len(result.symbol_scores) == 2
    assert result.trace.is_complete
    assert 0 <= result.signature.popcount <= 4
    assert result.learned_error is None


def test_agent_observe_can_apply_learning_step() -> None:
    """Learning changes the hidden state."""
    agent = NeuroSymbolicPredictiveAgent(PredictiveAgentConfig(input_dim=4, hidden_dim=2))
    before = agent.layer.mu.copy()

    result = agent.observe([0.5, 0.25, -0.25, -0.5], learn=True)

    assert result.learned_error is not None
    assert not np.array_equal(before, agent.layer.mu)


def test_agent_registers_additional_symbols() -> None:
    """New symbols take part in the ranking."""
    agent = NeuroSymbolicPredictiveAgent(PredictiveAgentConfig(input_dim=3, hidden_dim=2))

    agent.register_symbols(("go", "stop"))

    assert agent.num_symbols == 2
    result = agent.observe([0.1, -0.1, 0.2], top_k=2)
    assert [symbol for symbol, _score in result.symbol_scores] != []


@pytest.mark.parametrize(
    "config",
    [
        PredictiveAgentConfig(input_dim=1, hidden_dim=1, lr=0.01, precision=1.0),
    ],
)
def test_agent_rejects_invalid_observation_shape(config: PredictiveAgentConfig) -> None:
    """The number of values must be the one of the configuration."""
    agent = NeuroSymbolicPredictiveAgent(config)

    with pytest.raises(ValueError, match="expected 1"):
        agent.observe([0.1, 0.2])


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"input_dim": 0, "hidden_dim": 1}, "input_dim"),
        ({"input_dim": 1, "hidden_dim": 0}, "hidden_dim"),
        ({"input_dim": 1, "hidden_dim": 1, "lr": 0}, "lr"),
        ({"input_dim": 1, "hidden_dim": 1, "precision": 0}, "precision"),
    ],
)
def test_predictive_agent_config_validates_values(
    kwargs: dict[str, Any],
    message: str,
) -> None:
    """Sizes, learning rate and precision must be positive."""
    with pytest.raises(ValueError, match=message):
        PredictiveAgentConfig(**kwargs)


def test_agent_rejects_non_positive_top_k() -> None:
    """At least one symbol must be asked for."""
    agent = NeuroSymbolicPredictiveAgent(PredictiveAgentConfig(input_dim=2, hidden_dim=1))

    with pytest.raises(ValueError, match="top_k"):
        agent.observe([0.0, 0.0], top_k=0)


def test_agent_learns_symbols_from_examples() -> None:
    """An agent names an observation after the example that it resembles."""
    agent = NeuroSymbolicPredictiveAgent(PredictiveAgentConfig(input_dim=3, hidden_dim=2))
    agent.associate("up", [0.0, 0.1, 1.0])
    agent.associate("east", [1.0, 0.0, 0.1])

    assert agent.num_symbols == 2
    assert agent.observe([0.1, 0.0, 0.5]).symbol_scores[0][0] == "up"
    assert agent.observe([3.0, 0.2, 0.0]).symbol_scores[0][0] == "east"
    with pytest.raises(ValueError, match="expected 3"):
        agent.associate("up", [1.0])
