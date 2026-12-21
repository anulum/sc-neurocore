# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Behaviour probe models contracts

"""Focused behavior-probe models contracts."""

import hashlib
import json

from sc_neurocore.neurons.behavior_taxonomy import BEHAVIOR_TAGS
from sc_neurocore.studio.behavior_probe import (
    BEHAVIOR_PROBE_DURATION_MS,
    BEHAVIOR_PROBE_SCHEMA_VERSION,
    BEHAVIOR_PROBE_SEED,
    BEHAVIOR_SWEEP_CURRENTS,
    probe_model_behavior,
)


def test_probe_undrivable_model_is_resilient() -> None:
    """A model needing synaptic input records errors and is not drivable."""
    profile = probe_model_behavior("DendriticNMDANeuron")
    assert profile.drivable is False
    assert profile.behavior_tags == ()
    assert all(obs.error is not None for obs in profile.observations)


def test_probe_deterministic_model_reproduces() -> None:
    """A deterministic model yields a stable, non-empty, valid tag set."""
    first = probe_model_behavior("ThetaNeuron")
    second = probe_model_behavior("ThetaNeuron")
    assert first.behavior_tags == second.behavior_tags
    assert first.result_sha256 == second.result_sha256
    assert first.behavior_tags
    assert set(first.behavior_tags) <= BEHAVIOR_TAGS
    assert first.stochastic is False


def test_probe_strong_drive_reveals_tonic_firing() -> None:
    """The wide sweep reaches the strong-drive tonic regime of AdEx."""
    profile = probe_model_behavior("AdExNeuron")
    assert "excitable" in profile.behavior_tags
    assert "tonic" in profile.behavior_tags


def test_probe_records_seeded_poisson_default_as_reproducible() -> None:
    """The fixed replay seed keeps the measured default Poisson trace stable."""
    profile = probe_model_behavior("PoissonNeuron")
    assert profile.stochastic is False
    assert "stochastic" not in profile.behavior_tags
    assert "excitable" in profile.behavior_tags
    assert all(observation.reproducible for observation in profile.observations)


def _canonical_sha256(payload: object) -> str:
    """Hash a payload's canonical JSON: sorted keys, no spaces, no NaN."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def test_a_published_profile_carries_the_result_its_digests_seal() -> None:
    """Publish a probed profile whose digests seal its probe input and its measured result.

    The public form carries every field of the profile. Hashing the probe's input and the
    published tags, observations and stochastic flag as canonical JSON gives the profile's
    own digests, so the result a reader sees is the one the digest seals.
    """
    profile = probe_model_behavior("ThetaNeuron")
    public = profile.to_public_dict()

    assert public["name"] == "ThetaNeuron"
    assert public["schema_version"] == BEHAVIOR_PROBE_SCHEMA_VERSION
    assert public["evidence_classification"] == "measured"
    assert public["drivable"] is True
    assert public["stochastic"] is False
    assert public["duration_ms"] == float(BEHAVIOR_PROBE_DURATION_MS)
    assert public["currents"] == [float(current) for current in BEHAVIOR_SWEEP_CURRENTS]
    assert public["behavior_tags"] == list(profile.behavior_tags)
    assert public["observations"] == [obs.to_public_dict() for obs in profile.observations]
    result = {
        "behavior_tags": public["behavior_tags"],
        "observations": public["observations"],
        "stochastic": public["stochastic"],
    }
    probe_input = {
        "currents": public["currents"],
        "duration": public["duration_ms"],
        "name": "ThetaNeuron",
        "seed": BEHAVIOR_PROBE_SEED,
    }
    assert public["result_sha256"] == _canonical_sha256(result) == profile.result_sha256
    assert public["input_sha256"] == _canonical_sha256(probe_input) == profile.input_sha256
