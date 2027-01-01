# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Explainability Validation Tests

"""Validation and edge-case coverage for deterministic explainability replay."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.explainability.explainability import (
    ExplainabilityEngine,
    LFSRReplay,
    MultiLayerTrace,
    SpikeDecisionTree,
)


def test_empty_decision_tree_reports_identity_values() -> None:
    """Empty decision trees expose deterministic identity values."""
    tree = SpikeDecisionTree()

    assert tree.depth == 0
    assert tree.to_dict() == {}


def test_decision_node_leaf_status_tracks_child_edges() -> None:
    """Parent and child nodes report leaf status from their actual edges."""
    tree = SpikeDecisionTree()
    root = tree.add_decision("root", np.ones(8, dtype=np.uint8), threshold=4)
    child = tree.add_decision("child", np.zeros(8, dtype=np.uint8), threshold=4, parent=root)

    assert root.is_leaf is False
    assert child.is_leaf is True


def test_empty_multi_layer_rate_is_zero() -> None:
    """Missing layers return a zero spike rate instead of raising."""
    trace = MultiLayerTrace()

    assert trace.spike_rate_at_layer("missing") == 0.0


def test_verify_reports_bits_that_the_replay_does_not_give() -> None:
    """One wrong bit of the device is found; the decision still follows from its bits."""
    engine = ExplainabilityEngine(seed=0xACE1)
    observed = engine.replay_bitstream(32768, 32)
    engine.explain_spike("n0", 32768, 32, 16, observed=observed)
    assert engine.verify().replay_matches is True
    observed[0] ^= 1
    node = engine.explain_spike("n0", 32768, 32, 16, timestep=1, observed=observed)
    assert node.popcount == observed.sum()
    report = engine.verify()
    assert (report.replay_matches, report.all_hashes_valid) == (False, True)


def test_verify_reports_a_changed_node() -> None:
    """A decision that was altered afterwards no longer follows from its bits."""
    engine = ExplainabilityEngine()
    node = engine.explain_spike("n0", 32768, 32, 16)
    node.popcount += 1
    report = engine.verify()
    assert (report.replay_matches, report.all_hashes_valid) == (True, False)


def test_a_neuron_is_replayed_at_every_timestep() -> None:
    """Other thresholds, lengths and states of the generator belong to their own decision."""
    engine = ExplainabilityEngine(seed=0xACE1)
    generator = LFSRReplay(0x1234)
    for timestep, (threshold, length) in enumerate([(1000, 64), (60000, 64), (30000, 40)]):
        state = generator.reg
        node = engine.explain_spike(
            "n0",
            threshold,
            length,
            20,
            timestep=timestep,
            seed=state,
            observed=generator.encode(threshold, length),
        )
        assert node.lfsr_seed == state
    report = engine.verify()
    assert (report.replay_matches, report.all_hashes_valid) == (True, True)
    assert report.num_steps == 9


@pytest.mark.parametrize("bits", [[0, 1], [0, 2, 1], [0.5, 0, 1], [[0, 1, 1]]])
def test_observed_bits_are_checked_before_the_trace(bits: list[object]) -> None:
    """Another length or another number than zero and one is refused, and nothing is recorded."""
    engine = ExplainabilityEngine()
    with pytest.raises(ValueError, match="observed must hold 3 zeros and ones"):
        engine.explain_spike("n0", 32768, 3, 1, observed=np.array(bits))
    assert (engine.provenance.num_steps, engine.tree.num_nodes) == (0, 0)


def test_explain_spike_rejects_non_positive_bitstream_length_before_trace() -> None:
    """Invalid stream lengths are rejected before provenance is mutated."""
    engine = ExplainabilityEngine(seed=0xACE1)

    with pytest.raises(ValueError, match="bitstream_length must be positive"):
        engine.explain_spike("n0", threshold_q16=32768, bitstream_length=0, spike_threshold_count=0)

    assert engine.provenance.num_steps == 0
    assert engine.tree.num_nodes == 0


def test_explain_spike_rejects_threshold_outside_q16_range_before_trace() -> None:
    """Replay thresholds must remain inside the unsigned Q16 domain."""
    engine = ExplainabilityEngine(seed=0xACE1)

    with pytest.raises(ValueError, match="threshold_q16 must be an integer in \\[0, 65535\\]"):
        engine.explain_spike("n0", threshold_q16=65536, bitstream_length=8, spike_threshold_count=4)

    assert engine.provenance.num_steps == 0
    assert engine.tree.num_nodes == 0


def test_explain_spike_rejects_spike_threshold_outside_stream_bounds() -> None:
    """Spike-count thresholds must be reachable within the replayed stream."""
    engine = ExplainabilityEngine(seed=0xACE1)

    with pytest.raises(
        ValueError, match="spike_threshold_count must be between 0 and bitstream_length"
    ):
        engine.explain_spike("n0", threshold_q16=32768, bitstream_length=8, spike_threshold_count=9)

    assert engine.provenance.num_steps == 0
    assert engine.tree.num_nodes == 0


def test_replay_bitstream_rejects_invalid_external_parameters() -> None:
    """External bitstream replay applies the same Q16 and length guardrails."""
    engine = ExplainabilityEngine(seed=0xACE1)

    with pytest.raises(ValueError, match="threshold_q16 must be an integer in \\[0, 65535\\]"):
        engine.replay_bitstream(threshold_q16=-1, length=8)

    with pytest.raises(ValueError, match="length must be positive"):
        engine.replay_bitstream(threshold_q16=32768, length=0)
