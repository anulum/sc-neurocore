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
import struct

import numpy as np
import pytest

from sc_neurocore._native import learning_runtime as runtime
from sc_neurocore._native.learning_rust_layer import RustRuleLayer
from sc_neurocore._native.learning_validation import RULE_BCM, RULE_ELIGENT


@pytest.fixture(scope="module", autouse=True)
def native_learning_library() -> None:
    """Require the native learning library that CI's test job builds; its absence is a failure."""
    if not runtime.is_available():
        pytest.fail("the native learning library is required: build crates/autonomous_learning")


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


def _pack_scal_checkpoint(version: int, records: list[tuple[int, tuple[float, ...]]]) -> bytes:
    """Pack a native SCAL checkpoint frame using exact little-endian layout."""
    chunks = [b"SCAL", struct.pack("<II", version, len(records))]
    for rule_id, values in records:
        chunks.append(struct.pack("<II", rule_id, len(values)))
        if values:
            chunks.append(struct.pack(f"<{len(values)}f", *values))
    return b"".join(chunks)


def test_legacy_v1_eligent_and_bcm_checkpoints_migrate_and_upgrade_to_v2() -> None:
    """Pre-upgrade v1 ELIGENT and BCM checkpoints load cleanly and re-save as v2."""
    # Exact v1 layouts: 2-synapse ELIGENT = 52 B (3 floats/record); BCM = 44 B (2 floats/record).
    v1_eligent = _pack_scal_checkpoint(
        1,
        [
            (RULE_ELIGENT, (0.42, 1.05, 0.25)),
            (RULE_ELIGENT, (0.68, 0.98, 0.10)),
        ],
    )
    assert len(v1_eligent) == 52
    with RustRuleLayer(2, rule_type=RULE_ELIGENT, weight=0.5, param_a=0.1, param_b=1.0) as layer:
        layer.step(np.ones(2, dtype=bool), np.zeros(2, dtype=bool), np.full(2, 0.8), dt=1.0)
        layer.load_state_dict(
            {
                "count": 2,
                "rule_type": RULE_ELIGENT,
                "weight": 0.5,
                "param_a": 0.1,
                "param_b": 1.0,
                "mem_buffer": v1_eligent,
            }
        )
        assert np.allclose(layer.get_weights(), np.array([0.42, 0.68], dtype=np.float32), atol=1e-6)
        upgraded = layer.get_state_dict()
        payload = upgraded["mem_buffer"]
        assert isinstance(payload, bytes)
        assert payload[:4] == b"SCAL"
        assert struct.unpack_from("<II", payload, 4) == (2, 2)
        assert len(payload) == 60
        # Re-saving upgraded v2 state preserves exact 20-step continuation.
        with RustRuleLayer(2, rule_type=RULE_ELIGENT, weight=0.5, param_a=0.1, param_b=1.0) as copy:
            copy.load_state_dict(upgraded)
            pre = np.array([True, False], dtype=bool)
            post = np.array([False, True], dtype=bool)
            rew = np.array([0.25, -0.15], dtype=np.float32)
            for _ in range(20):
                layer.step(pre, post, rew, dt=1.0)
                copy.step(pre, post, rew, dt=1.0)
            assert copy.get_state_dict() == layer.get_state_dict()

    v1_bcm = _pack_scal_checkpoint(
        1,
        [
            (RULE_BCM, (0.37, 0.52)),
            (RULE_BCM, (0.61, 0.48)),
        ],
    )
    assert len(v1_bcm) == 44
    with RustRuleLayer(2, rule_type=RULE_BCM, weight=0.5, param_a=0.05, param_b=5.0) as bcm:
        bcm.step(np.ones(2, dtype=bool), np.ones(2, dtype=bool), np.zeros(2), dt=1.0)
        bcm.load_state_dict(
            {
                "count": 2,
                "rule_type": RULE_BCM,
                "weight": 0.5,
                "param_a": 0.05,
                "param_b": 5.0,
                "mem_buffer": v1_bcm,
            }
        )
        assert np.allclose(bcm.get_weights(), np.array([0.37, 0.61], dtype=np.float32), atol=1e-6)
        upgraded_bcm = bcm.get_state_dict()
        bcm_payload = upgraded_bcm["mem_buffer"]
        assert isinstance(bcm_payload, bytes)
        assert struct.unpack_from("<II", bcm_payload, 4) == (2, 2)
        assert len(bcm_payload) == 52
        with RustRuleLayer(2, rule_type=RULE_BCM, weight=0.5, param_a=0.05, param_b=5.0) as copy:
            copy.load_state_dict(upgraded_bcm)
            for step_idx in range(20):
                post_spikes = np.full(2, step_idx % 2 == 0, dtype=bool)
                bcm.step(np.ones(2, dtype=bool), post_spikes, np.zeros(2), dt=1.0)
                copy.step(np.ones(2, dtype=bool), post_spikes, np.zeros(2), dt=1.0)
            assert copy.get_state_dict() == bcm.get_state_dict()


def test_mismatched_checkpoint_version_widths_fail_atomically() -> None:
    """Wrong record widths for v1 or v2 fail atomically without mutating live weights."""
    bad_eligent_payloads = [
        _pack_scal_checkpoint(
            2, [(RULE_ELIGENT, (0.4, 1.0, 0.1)), (RULE_ELIGENT, (0.4, 1.0, 0.1))]
        ),
        _pack_scal_checkpoint(
            1, [(RULE_ELIGENT, (0.4, 1.0, 0.1, 0.4)), (RULE_ELIGENT, (0.4, 1.0, 0.1, 0.4))]
        ),
        _pack_scal_checkpoint(
            3, [(RULE_ELIGENT, (0.4, 1.0, 0.1, 0.4)), (RULE_ELIGENT, (0.4, 1.0, 0.1, 0.4))]
        ),
    ]
    with RustRuleLayer(2, rule_type=RULE_ELIGENT, weight=0.5, param_a=0.1, param_b=1.0) as layer:
        layer.step(np.ones(2, dtype=bool), np.zeros(2, dtype=bool), np.array([0.4, -0.2]), dt=1.0)
        before = layer.get_state_dict()
        for payload in bad_eligent_payloads:
            with pytest.raises(ValueError, match="invalid or incompatible"):
                layer.load_state_dict({**before, "mem_buffer": payload})
            assert layer.get_state_dict() == before

    bad_bcm_payloads = [
        _pack_scal_checkpoint(2, [(RULE_BCM, (0.4, 0.5)), (RULE_BCM, (0.4, 0.5))]),
        _pack_scal_checkpoint(1, [(RULE_BCM, (0.4, 0.5, 0.1)), (RULE_BCM, (0.4, 0.5, 0.1))]),
        _pack_scal_checkpoint(3, [(RULE_BCM, (0.4, 0.5, 0.1)), (RULE_BCM, (0.4, 0.5, 0.1))]),
    ]
    with RustRuleLayer(2, rule_type=RULE_BCM, weight=0.5, param_a=0.05, param_b=5.0) as bcm:
        bcm.step(np.ones(2, dtype=bool), np.ones(2, dtype=bool), np.zeros(2), dt=1.0)
        before_bcm = bcm.get_state_dict()
        for payload in bad_bcm_payloads:
            with pytest.raises(ValueError, match="invalid or incompatible"):
                bcm.load_state_dict({**before_bcm, "mem_buffer": payload})
            assert bcm.get_state_dict() == before_bcm
