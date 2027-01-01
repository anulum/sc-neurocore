# Spike Noise and Privacy Accounting

Random noise on single spikes, a sum of its privacy cost, a simple membership test, and governance
contracts for deployments with personal data.

## What the noise covers

| Mechanism | What it does | Cost for one entry |
|-----------|--------------|--------------------|
| `"randomized_response"` | Flips each entry with probability `p = 1/(1+e^ε)` | ε |
| `"subsampling"` | Drops each spike with probability `p = 1/(1+e^ε)` | Infinite: a spike that comes through proves a spike |

ε covers the value of one entry of the raster. Rasters that differ in k entries cost k·ε, so a whole
recording of T steps and N neurons costs up to T·N·ε. This module does not protect whole recordings or
persons.

## Components

- **`SpikeLevelDP`**: the noise.

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `epsilon` | 1.0 | Sets the noise: a smaller value changes more entries |
| `mechanism` | `"randomized_response"` | One of the two mechanisms above |
| `seed` | 42 | A fixed seed repeats the noise, for tests; `None` takes a seed from the operating system |

`privatize(spikes)` returns the raster with noise. `per_step_epsilon` is the cost of one call.

- **`PrivacyAccountant`**: adds up the cost.

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `target_epsilon` | 1.0 | Total privacy budget |
| `target_delta` | 1e-5 | Failure probability, reported and not used in the sum |

Properties: `spent_epsilon`, `remaining_epsilon`, `budget_exhausted`. Methods:
`record_step(step_epsilon)`, `summary()`.

- **`MembershipAudit`**: tries one simple attack. It calls a sample a member of the training data when
  the output is larger than the midpoint of both groups. `accuracy` is the share it gets right (0.5 is
  guessing), and `vulnerable` is true above 0.6. A low accuracy shows that this attack fails, not that
  the model is safe.

## Governance Contracts

The `sc_neurocore.privacy.governance` module defines the deterministic manifest
surface for neural and BCI deployments that need privacy evidence before data or
model artefacts leave a controlled environment.

| Contract | Purpose |
|----------|---------|
| `ConsentBoundary` | Participant identity, legal basis, telemetry consent, allowed purposes, consent token, and issue timestamp. |
| `RetentionPolicy` | Raw-stream, model-artefact and audit-log retention windows bounded by one maximum horizon. |
| `RedactionPolicy` | Field-level redaction activation, protected fields, and replacement marker. |
| `TelemetryPolicy` | Telemetry enablement, sink name, and sampling interval. |
| `ProvenanceRecord` | Artefact URI, hash algorithm, hash value, artefact type, and source system. The value must have the length of its algorithm in hexadecimal digits. |
| `IntegratorResponsibility` | Integrator contact, operational responsibilities, and release approval requirement. |
| `PrivacyFeatureFlags` | Differential-privacy, federated-learning, telemetry logging, and audit-flag activation. |
| `GovernanceContract` | Cross-section contract that fails closed when enabled telemetry lacks consent or redaction, with or without the logging feature, or when an enabled feature lacks its audit flag or the audit is off. |

```python
from sc_neurocore.privacy import GovernanceContract

manifest = {
    "consent_boundary": {
        "participant_id": "subject-001",
        "consent_basis": "informed_consent",
        "allow_telemetry": True,
        "allowed_purposes": ["training", "telemetry"],
        "consent_token": "token-001",
        "issued_at_unix": 1735689600,
    },
    "retention_policy": {
        "raw_stream_days": 30,
        "model_artifacts_days": 365,
        "audit_log_days": 90,
        "max_days": 3650,
    },
    "redaction_policy": {"enabled": True, "fields": ["patient_id"], "replacement": "***"},
    "telemetry": {"enabled": True, "sink": "local-bundle", "sampling_interval_ms": 250},
    "provenance": [
        {
            "artifact_type": "model",
            "artifact_uri": "file://models/model-v1.scn",
            "hash_algorithm": "sha256",
            "artifact_hash": "0123456789abcdef" * 4,
            "source_system": "git",
        }
    ],
    "integrator": {
        "name": "hospital-integrator",
        "contact": "security@hospital.example",
        "responsibilities": ["remove_patient_identifiers"],
        "release_approval_required": True,
    },
    "features": {
        "enable_differential_privacy": False,
        "enable_federated_learning": False,
        "enable_telemetry_logging": True,
        "audit_enabled": True,
        "audit_flags": ["telemetry"],
    },
}
contract = GovernanceContract.from_dict(manifest)
assert contract.active_features() == ("telemetry_logging",)
signed_manifest = contract.to_dict()
```

The governance surface is intentionally dependency-free and does not have a
polyglot compute counterpart. The suites `tests/test_privacy_governance_*.py` test it.

## Usage

```python
import numpy as np
from sc_neurocore.privacy import MembershipAudit, PrivacyAccountant, SpikeLevelDP

rng = np.random.default_rng(42)
spikes = rng.integers(0, 2, (100, 64)).astype(np.int8)

dp = SpikeLevelDP(epsilon=1.0, seed=None)
accountant = PrivacyAccountant(target_epsilon=10.0)
noisy_spikes = dp.privatize(spikes)
accountant.record_step(dp.per_step_epsilon)
print(accountant.summary())

members = [rng.random((100, 64)) for _ in range(20)]
others = [rng.random((100, 64)) for _ in range(20)]
result = MembershipAudit(run_fn=lambda sample: sample.mean(axis=0)).audit(members, others)
print(f"Accuracy of the attack: {result['accuracy']:.2f}")
```

See [Tutorial 62](../tutorials/62_privacy.md).

::: sc_neurocore.privacy
    options:
      show_root_heading: true
