# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Rust rule-layer bridge tests

"""Native probability-stream replay, independence and checkpoint witnesses."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pytest

from sc_neurocore._native import learning_runtime as runtime
from sc_neurocore._native.learning_rust_layer import RustRuleLayer

pytestmark = pytest.mark.skipif(
    not runtime.is_available(), reason="native learning library required"
)


@pytest.fixture(autouse=True)
def deterministic_mode_cleanup() -> Iterator[None]:
    """Isolate the process-wide deterministic configuration for each witness."""
    runtime.set_deterministic_mode()
    yield
    runtime.set_deterministic_mode()


def test_deterministic_layers_advance_and_replay_independently() -> None:
    """Independent layers replay each advancing deterministic batch exactly."""
    runtime.set_deterministic_mode(2718)
    with RustRuleLayer(256) as left, RustRuleLayer(256) as right:
        probabilities = np.full(256, 0.5)
        rewards = np.zeros(256)
        states = []
        for _ in range(6):
            left.reset()
            left.step_analog(probabilities, probabilities, rewards)
            states.append(left.get_state_dict()["mem_buffer"])
        for expected in states:
            right.reset()
            right.step_analog(probabilities, probabilities, rewards)
            assert right.get_state_dict()["mem_buffer"] == expected
        assert len(set(states)) == len(states), (
            "deterministic mode must advance, not freeze samples"
        )


@pytest.mark.parametrize("configured", [None, 17])
def test_checkpoint_restores_next_probability_step(configured: int | None) -> None:
    """A restored native checkpoint continues every subsequent sampled step."""
    runtime.set_deterministic_mode(configured)
    with RustRuleLayer(128) as uninterrupted, RustRuleLayer(128) as restored:
        probabilities = np.full(128, 0.5)
        rewards = np.zeros(128)
        for _ in range(4):
            uninterrupted.step_analog(probabilities, probabilities, rewards)
        state = uninterrupted.get_state_dict()
        restored.load_state_dict(state)
        for _ in range(3):
            uninterrupted.step_analog(probabilities, probabilities, rewards)
            restored.step_analog(probabilities, probabilities, rewards)
            assert restored.get_state_dict() == uninterrupted.get_state_dict()


def test_invalid_probability_step_does_not_consume_sequence() -> None:
    """Rejected input leaves the next native sampling step untouched."""
    with RustRuleLayer(64) as left, RustRuleLayer(64) as right:
        with pytest.raises(ValueError):
            left.step_analog(np.full(64, 2.0), np.zeros(64), np.zeros(64))
        left.step_analog(np.full(64, 0.5), np.full(64, 0.5), np.zeros(64))
        right.step_analog(np.full(64, 0.5), np.full(64, 0.5), np.zeros(64))
        assert left.get_state_dict() == right.get_state_dict()


def test_explicit_batch_seed_replays_outside_deterministic_mode() -> None:
    """An explicitly supplied CPU batch seed remains replayable after reset."""
    with RustRuleLayer(128) as layer:
        probabilities = np.full(128, 0.5)
        rewards = np.zeros(128)
        layer.step_analog(probabilities, probabilities, rewards, seed=123)
        expected = layer.get_state_dict()["mem_buffer"]
        layer.reset()
        layer.step_analog(probabilities, probabilities, rewards, seed=123)
        assert layer.get_state_dict()["mem_buffer"] == expected
