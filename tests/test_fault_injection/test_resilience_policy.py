# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Seeded fault-response policy tests

"""The plan that the policy chooses, and the inputs that are refused."""

from __future__ import annotations

import json

import numpy as np
import pytest

from sc_neurocore.fault_injection import (
    DegradationAction,
    DegradationPlan,
    FaultModel,
    GracefulDegradationPolicy,
    SeededFaultObservation,
)
from sc_neurocore.stochastic_doctor.diagnostics import AuditSeverity, BitstreamAuditReport


def test_zero_ber_keeps_nominal_plan_and_replay_seed() -> None:
    """Without faults the layer stays as it is."""
    bitstreams = np.array([[0, 1, 0, 1]], dtype=np.uint8)
    policy = GracefulDegradationPolicy()

    plan = policy.evaluate(
        bitstreams,
        layer_id="L0",
        fault_model=FaultModel.BIT_FLIP,
        ber=0.0,
        seed=123,
    )

    assert plan.action == DegradationAction.NOMINAL
    assert plan.replay_seed == 123
    assert plan.recommended_bitstream_length == 4
    assert plan.observation.affected_bits == 0
    assert plan.to_dict()["audit_status"] == "OK"


def test_identical_streams_trigger_replay_with_seed() -> None:
    """Identical streams are replayed with the seed at a greater length."""
    bitstreams = np.tile(np.array([1, 0, 1, 0, 1, 0, 1, 0], dtype=np.uint8), (3, 1))
    policy = GracefulDegradationPolicy(max_bitstream_length=64)

    plan = policy.evaluate(
        bitstreams,
        layer_id="correlated",
        fault_model=FaultModel.BIT_FLIP,
        ber=0.0,
        seed=77,
    )

    assert plan.action == DegradationAction.REPLAY_WITH_SEED
    assert plan.replay_seed == 77
    assert plan.recommended_bitstream_length == 32
    assert plan.observation.audit.status.value == "CRITICAL"


def test_seeded_fault_observation_is_deterministic() -> None:
    """Two evaluations with one seed give the same plan."""
    rng = np.random.default_rng(42)
    bitstreams = rng.integers(0, 2, size=(4, 64), dtype=np.uint8)
    policy = GracefulDegradationPolicy()

    first = policy.evaluate(
        bitstreams,
        layer_id="L1",
        fault_model=FaultModel.STUCK_AT_0,
        ber=0.2,
        seed=5,
    )
    second = policy.evaluate(
        bitstreams,
        layer_id="L1",
        fault_model=FaultModel.STUCK_AT_0,
        ber=0.2,
        seed=5,
    )

    assert first.to_dict() == second.to_dict()


def test_affected_ratio_can_extend_bitstream_without_critical_audit() -> None:
    """Many changed bits lengthen the stream though the audit is not critical."""
    bitstreams = np.array([[1, 0] * 32], dtype=np.uint8)
    policy = GracefulDegradationPolicy(
        warning_affected_ratio=0.001,
        critical_affected_ratio=1.0,
    )

    plan = policy.evaluate(
        bitstreams,
        layer_id="ratio",
        fault_model=FaultModel.BIT_FLIP,
        ber=0.05,
        seed=9,
    )

    assert plan.action == DegradationAction.EXTEND_BITSTREAM
    assert plan.recommended_bitstream_length == 128
    assert plan.observation.affected_bits > 0


@pytest.mark.parametrize(
    ("shape", "message"),
    [((64,), "shape"), ((0, 64), "at least one neuron"), ((3, 0), "one bit")],
)
def test_layer_needs_both_neurons_and_bits(shape: tuple[int, ...], message: str) -> None:
    """A one-dimensional vector or a missing axis cannot define a layer trial."""
    policy = GracefulDegradationPolicy()
    with pytest.raises(ValueError, match=message):
        policy.evaluate(
            np.zeros(shape, dtype=np.uint8),
            layer_id="input",
            fault_model=FaultModel.BIT_FLIP,
            ber=1.0,
            seed=3,
        )


def test_rejects_non_binary_bitstreams() -> None:
    """An array that holds something else than bits is refused."""
    policy = GracefulDegradationPolicy()

    decoded = json.loads('{"bitstreams": [[0, 1]], "layer_id": "bad", "ber": 0.0, "seed": 1}')
    with pytest.raises(ValueError, match="numpy.ndarray"):
        policy.evaluate(fault_model=FaultModel.BIT_FLIP, **decoded)
    with pytest.raises(ValueError, match="numeric dtype"):
        policy.evaluate(
            np.array([["0", "1"]]), layer_id="bad", fault_model=FaultModel.BIT_FLIP, ber=0.0, seed=1
        )
    with pytest.raises(ValueError, match="finite"):
        policy.evaluate(
            np.array([[0.0, np.nan]], dtype=np.float64),
            layer_id="bad",
            fault_model=FaultModel.BIT_FLIP,
            ber=0.0,
            seed=1,
        )
    for value in (2, 256, -255, 0.9):
        with pytest.raises(ValueError, match="0/1"):
            policy.evaluate(
                np.array([[0, value]]),
                layer_id="bad",
                fault_model=FaultModel.BIT_FLIP,
                ber=0.0,
                seed=1,
            )


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        ('{"layer_id": ""}', "layer_id"),
        ('{"fault_model": "bit_flip"}', "fault_model"),
        ('{"ber": 1.1}', "ber"),
        ('{"ber": false}', "ber"),
        ('{"seed": 1.5}', "seed"),
    ],
)
def test_evaluate_rejects_invalid_call_contracts(payload: str, match: str) -> None:
    """Refuse malformed layer settings before applying an injection."""
    policy = GracefulDegradationPolicy()
    request = json.loads(payload)
    request.setdefault("layer_id", "L0")
    request.setdefault("fault_model", FaultModel.BIT_FLIP)
    request.setdefault("ber", 0.0)
    request.setdefault("seed", 1)
    with pytest.raises(ValueError, match=match):
        policy.evaluate(np.array([[0, 1]], dtype=np.uint8), **request)


def test_observation_affected_bits_are_bounded_by_layer_size() -> None:
    """No more bits change than the layer has."""
    policy = GracefulDegradationPolicy()
    bitstreams = np.array([[0, 1, 0, 1], [1, 0, 1, 0]], dtype=np.uint8)
    plan = policy.evaluate(
        bitstreams,
        layer_id="L0",
        fault_model=FaultModel.BIT_FLIP,
        ber=0.2,
        seed=5,
    )
    assert 0 <= plan.observation.affected_bits <= bitstreams.size


def test_seeded_fault_observation_rejects_invalid_contracts() -> None:
    """More changed bits than the stream is long are refused."""
    with pytest.raises(ValueError, match="affected_bits"):
        SeededFaultObservation(
            layer_id="L0",
            seed=1,
            fault_model=FaultModel.BIT_FLIP,
            ber=0.1,
            affected_bits=9,
            bitstream_length=8,
            affected_ratio=0.2,
            audit=BitstreamAuditReport(
                layer="L0", stream_length=8, num_neurons=1, status=AuditSeverity.OK
            ),
        )


def test_degradation_plan_rejects_invalid_contracts() -> None:
    """A recommended length of zero is refused."""
    observation = SeededFaultObservation(
        layer_id="L0",
        seed=1,
        fault_model=FaultModel.BIT_FLIP,
        ber=0.1,
        affected_bits=1,
        bitstream_length=8,
        affected_ratio=0.125,
        audit=BitstreamAuditReport(
            layer="L0", stream_length=8, num_neurons=1, status=AuditSeverity.OK
        ),
    )
    with pytest.raises(ValueError, match="recommended_bitstream_length"):
        DegradationPlan(
            action=DegradationAction.NOMINAL,
            observation=observation,
            recommended_bitstream_length=0,
            replay_seed=1,
            reason="ok",
        )


def test_evaluate_rejects_a_multiplier_changed_before_replay() -> None:
    """Reject a zero multiplier even if the policy was valid at construction."""
    policy = GracefulDegradationPolicy()
    streams = np.array([[0, 1, 1, 0]], dtype=np.uint8)
    first = policy.evaluate(
        streams, layer_id="L0", fault_model=FaultModel.BIT_FLIP, ber=1.0, seed=1
    )
    assert first.action == DegradationAction.REPLAY_WITH_SEED
    policy.critical_length_multiplier = 0
    with pytest.raises(ValueError, match="multiplier"):
        policy.evaluate(streams, layer_id="L0", fault_model=FaultModel.BIT_FLIP, ber=1.0, seed=1)


def test_nominal_plan_respects_max_bitstream_length_cap() -> None:
    """The largest length limits a plan without degradation too."""
    policy = GracefulDegradationPolicy(max_bitstream_length=4)
    plan = policy.evaluate(
        np.array([[0, 1, 0, 1, 1, 0, 1, 0]], dtype=np.uint8),
        layer_id="L0",
        fault_model=FaultModel.BIT_FLIP,
        ber=0.0,
        seed=1,
    )
    assert plan.action == DegradationAction.NOMINAL
    assert plan.observation.bitstream_length == 8
    assert plan.recommended_bitstream_length == 4


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        ('{"doctor": null}', "doctor"),
        ('{"warning_affected_ratio": true}', "warning_affected_ratio"),
        ('{"warning_affected_ratio": -0.1}', "warning_affected_ratio"),
        ('{"critical_affected_ratio": 1.1}', "critical_affected_ratio"),
        ('{"warning_affected_ratio": 0.5, "critical_affected_ratio": 0.1}', "cannot exceed"),
        ('{"warning_length_multiplier": 0}', "warning_length_multiplier"),
        ('{"critical_length_multiplier": 0}', "critical_length_multiplier"),
        ('{"warning_length_multiplier": 4, "critical_length_multiplier": 2}', "cannot exceed"),
        ('{"max_bitstream_length": 0}', "max_bitstream_length"),
    ],
)
def test_rejects_invalid_policy_contracts(payload: str, match: str) -> None:
    """A limit or a multiplier outside its range is refused by its name."""
    with pytest.raises(ValueError, match=match):
        GracefulDegradationPolicy(**json.loads(payload))
