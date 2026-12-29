# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Fault counts across a complete layer

"""Relate the layer total to the width of each stream after a seeded replay."""

from __future__ import annotations

from dataclasses import asdict, replace

import numpy as np
import pytest

from sc_neurocore.fault_injection import (
    DegradationAction,
    DegradationPlan,
    FaultModel,
    GracefulDegradationPolicy,
    SeededFaultObservation,
)


@pytest.mark.parametrize("rows", [1, 2, 8])
def test_complete_flip_counts_every_stream_but_extends_one_width(rows: int) -> None:
    """Every bit can change while the recommended length stays per neuron."""
    streams = np.random.default_rng(7).integers(0, 2, size=(rows, 64), dtype=np.uint8)
    plan = GracefulDegradationPolicy().evaluate(
        streams, layer_id="output", fault_model=FaultModel.BIT_FLIP, ber=1.0, seed=41
    )
    observed = plan.observation
    assert observed.audit.num_neurons == rows
    assert observed.bitstream_length == observed.audit.stream_length == 64
    assert observed.affected_bits == streams.size
    assert observed.affected_ratio == 1.0
    assert plan.action == DegradationAction.REPLAY_WITH_SEED
    assert plan.recommended_bitstream_length == 256
    assert plan.replay_seed == 41
    with pytest.raises(ValueError, match="affected_bits"):
        replace(observed, affected_bits=streams.size + 1)


def test_layer_shape_must_explain_the_reported_count() -> None:
    """A malformed report cannot inflate the capacity of a layer."""
    streams = np.random.default_rng(9).integers(0, 2, size=(3, 64), dtype=np.uint8)
    plan = GracefulDegradationPolicy().evaluate(
        streams, layer_id="encoder", fault_model=FaultModel.BIT_FLIP, ber=0.5, seed=11
    )
    observed = plan.observation
    assert 64 < observed.affected_bits < streams.size
    assert observed.affected_ratio == observed.affected_bits / streams.size
    with pytest.raises(ValueError, match="audit must be"):
        SeededFaultObservation(**asdict(observed))
    with pytest.raises(ValueError, match="stream_length"):
        replace(observed, audit=replace(observed.audit, stream_length=True))
    with pytest.raises(ValueError, match="stream_length"):
        replace(observed, bitstream_length=128)
    with pytest.raises(ValueError, match="num_neurons"):
        replace(observed, audit=replace(observed.audit, num_neurons=0))
    with pytest.raises(ValueError, match="num_neurons"):
        replace(observed, audit=replace(observed.audit, num_neurons=True))
    with pytest.raises(ValueError, match="affected_bits"):
        replace(observed, audit=replace(observed.audit, num_neurons=1))


@pytest.fixture
def replay() -> DegradationPlan:
    """Issue a real two-stream replay with every bit changed."""
    streams = np.array([[0, 1, 0, 1], [1, 1, 0, 0]], dtype=np.uint8)
    return GracefulDegradationPolicy().evaluate(
        streams, layer_id="readout", fault_model=FaultModel.BIT_FLIP, ber=1.0, seed=13
    )


def test_observation_requires_the_original_trial_identity(replay: DegradationPlan) -> None:
    """A missing layer, a boolean seed and an unparsed fault name cannot identify a trial."""
    trial = replay.observation
    report = replay.to_dict()
    assert (report["layer_id"], report["seed"]) == ("readout", 13)
    assert report["fault_model"] == FaultModel.BIT_FLIP.value
    with pytest.raises(ValueError, match="layer_id"):
        replace(trial, layer_id=" ")
    with pytest.raises(ValueError, match="seed"):
        replace(trial, seed=False)
    with pytest.raises(ValueError, match="fault_model"):
        replace(trial, fault_model=report["fault_model"])


def test_report_cannot_confuse_counts_with_rates(replay: DegradationPlan) -> None:
    """Refuse negative counts and undefined or boolean rates on a complete flip."""
    trial = replay.observation
    assert trial.affected_bits == 8
    assert trial.affected_ratio == trial.ber == 1.0
    with pytest.raises(ValueError, match="affected_bits"):
        replace(trial, affected_bits=-1)
    with pytest.raises(ValueError, match="ber"):
        replace(trial, ber=True)
    with pytest.raises(ValueError, match="ber"):
        replace(trial, ber=float("nan"))
    with pytest.raises(ValueError, match="affected_ratio"):
        replace(trial, affected_ratio=True)
    with pytest.raises(ValueError, match="affected_ratio"):
        replace(trial, affected_ratio=1.01)


def test_replay_summary_does_not_replace_the_decision(replay: DegradationPlan) -> None:
    """The compact report describes a replay but cannot serve as the typed plan."""
    report = replay.to_dict()
    assert report["action"] == DegradationAction.REPLAY_WITH_SEED.value
    assert report["recommended_bitstream_length"] == 16
    assert report["replay_seed"] == 13
    assert report["affected_bits"] == 8
    with pytest.raises(ValueError, match="action"):
        replace(replay, action=report["action"])
    with pytest.raises(ValueError, match="observation"):
        DegradationPlan(**asdict(replay))
    with pytest.raises(ValueError, match="replay_seed"):
        replace(replay, replay_seed=True)
    with pytest.raises(ValueError, match="reason"):
        replace(replay, reason=" ")
