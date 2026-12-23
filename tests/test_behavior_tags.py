# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Behaviour facet catalogue gate

"""Gate for the measured behaviour facet of the descriptor corpus.

Every model's committed ``behavior_tags`` must be drawn from the controlled
vocabulary and must equal the recorded measurement in ``behavior_evidence.json``.
These tests are fast: they compare the committed tags with the recorded
measurement and run no simulation, so they find a tag set that was edited by
hand. That the recorded measurement still holds for the models is compared by
``tools/populate_behavior_tags.py --check``, which the hosted job
``behaviour-tags`` runs; ``test_behavior_probe_models.py`` proves that the probe
gives the same result twice.
"""

from __future__ import annotations

from sc_neurocore.neurons.behavior_taxonomy import BEHAVIOR_TAGS, validate_behavior_tags
from sc_neurocore.neurons.model_catalogue import load_descriptor
from sc_neurocore.neurons.model_registry import MODEL_MODULES
from sc_neurocore.studio.behavior_probe import (
    BEHAVIOR_PROBE_SCHEMA_VERSION,
    BEHAVIOR_SWEEP_CURRENTS,
    behavior_tags_for,
    load_behavior_evidence,
)


def test_manifest_declares_the_recorded_sweep() -> None:
    """The recorded manifest carries the current sweep schema and ladder."""
    manifest = load_behavior_evidence()
    assert manifest["schema_version"] == BEHAVIOR_PROBE_SCHEMA_VERSION
    assert tuple(manifest["sweep"]["currents"]) == BEHAVIOR_SWEEP_CURRENTS


def test_manifest_records_exactly_the_registered_models() -> None:
    """Every registered model has a recorded measurement, and no former model keeps one."""
    assert sorted(load_behavior_evidence()["models"]) == sorted(MODEL_MODULES)


def test_every_descriptor_tag_is_in_the_vocabulary() -> None:
    """No descriptor names a behaviour tag outside the controlled vocabulary."""
    offenders: list[str] = []
    for class_name in MODEL_MODULES:
        descriptor = load_descriptor(class_name)
        assert descriptor is not None
        for tag in descriptor.behavior_tags:
            if tag not in BEHAVIOR_TAGS:
                offenders.append(f"{class_name}.{tag}")
    assert offenders == [], f"behaviour tags outside the vocabulary: {offenders}"


def test_descriptor_tags_match_the_recorded_measurement() -> None:
    """Each descriptor's committed tags equal the recorded measurement."""
    manifest = load_behavior_evidence()
    mismatched: list[str] = []
    for class_name in MODEL_MODULES:
        descriptor = load_descriptor(class_name)
        assert descriptor is not None
        committed = validate_behavior_tags(descriptor.behavior_tags)
        measured = validate_behavior_tags(behavior_tags_for(class_name, manifest))
        if committed != measured:
            mismatched.append(f"{class_name}: {list(committed)} != {list(measured)}")
    assert mismatched == [], f"descriptor tags disagree with the measurement: {mismatched[:20]}"


def test_some_models_have_measured_behaviour() -> None:
    """The facet is populated, not vacuously empty across the catalogue."""
    tagged = 0
    for class_name in MODEL_MODULES:
        descriptor = load_descriptor(class_name)
        assert descriptor is not None
        if descriptor.behavior_tags:
            tagged += 1
    assert tagged > 100, f"only {tagged} models carry measured behaviour tags"
