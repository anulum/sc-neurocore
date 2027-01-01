# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for contradictions in a privacy contract

"""A privacy contract whose sections contradict each other is refused."""

from __future__ import annotations

from typing import Any

import pytest

from sc_neurocore.privacy.governance import GovernanceContract
from tests.privacy_governance_support import minimal_contract_payload


def _without_logging() -> dict[str, Any]:
    """Return the valid contract without its logging feature, telemetry still on."""
    payload = minimal_contract_payload()
    payload["features"] |= {
        "enable_telemetry_logging": False,
        "audit_enabled": False,
        "audit_flags": [],
    }
    return payload


@pytest.mark.parametrize(
    ("section", "field", "message"),
    [
        ("consent_boundary", "allow_telemetry", "^telemetry requires telemetry consent$"),
        ("redaction_policy", "enabled", "^telemetry requires redaction$"),
    ],
)
def test_enabled_telemetry_needs_consent_without_the_logging_feature(
    section: str, field: str, message: str
) -> None:
    """A participant who refuses telemetry is not sampled, whatever the features say."""
    payload = _without_logging()
    assert GovernanceContract.from_dict(payload).telemetry.enabled
    payload[section][field] = False
    with pytest.raises(ValueError, match=message):
        GovernanceContract.from_dict(payload)
    payload["telemetry"]["enabled"] = False
    assert GovernanceContract.from_dict(payload).active_features() == ()


@pytest.mark.parametrize("feature", ["differential_privacy", "federated_learning"])
def test_an_enabled_feature_needs_a_running_audit(feature: str) -> None:
    """The name of a flag is not enough when the audit is switched off."""
    payload = _without_logging()
    payload["features"] |= {f"enable_{feature}": True, "audit_flags": [feature]}
    with pytest.raises(ValueError, match=f"{feature} requires audit_enabled"):
        GovernanceContract.from_dict(payload)
    payload["features"]["audit_enabled"] = True
    assert GovernanceContract.from_dict(payload).active_features() == (feature,)


@pytest.mark.parametrize(
    ("algorithm", "digest", "digits"),
    [("sha256", "abc123", 64), ("SHA-512", "0" * 64, 128), ("sha256", "g" * 64, 64)],
)
def test_a_hash_has_the_form_of_its_algorithm(algorithm: str, digest: str, digits: int) -> None:
    """A text that the algorithm cannot give is no provenance."""
    payload = minimal_contract_payload()
    payload["provenance"][0] |= {"hash_algorithm": algorithm, "artifact_hash": digest}
    with pytest.raises(ValueError, match=f"{digits} hexadecimal digits for {algorithm}"):
        GovernanceContract.from_dict(payload)
    payload["provenance"][0]["artifact_hash"] = "0aF" * (digits // 3) + "0" * (digits % 3)
    assert GovernanceContract.from_dict(payload).provenance[0].hash_algorithm == algorithm


def test_an_algorithm_of_the_integrator_is_taken_as_it_is() -> None:
    """The length is checked only for the algorithms that Python knows."""
    payload = minimal_contract_payload()
    payload["provenance"][0] |= {"hash_algorithm": "blake3", "artifact_hash": "af13"}
    assert GovernanceContract.from_dict(payload).provenance[0].artifact_hash == "af13"


@pytest.mark.parametrize(
    ("section", "field"),
    [
        ("consent_boundary", "issued_at_unix"),
        ("retention_policy", "raw_stream_days"),
        ("telemetry", "sampling_interval_ms"),
    ],
)
def test_a_truth_value_is_no_number(section: str, field: str) -> None:
    """``True`` does not count as one day, one second or one millisecond."""
    payload = minimal_contract_payload()
    payload[section][field] = True
    with pytest.raises(ValueError, match=field):
        GovernanceContract.from_dict(payload)
