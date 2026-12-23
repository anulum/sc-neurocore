# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Behaviour probe manifest contracts

"""Focused behaviour probe manifest contracts."""

from typing import Any, cast

import pytest

from sc_neurocore.studio.behavior_probe import (
    BEHAVIOR_SWEEP_CURRENTS,
    behavior_tags_for,
    probe_all_models,
    renew_behavior_evidence,
)


def test_probe_all_models_manifest_shape() -> None:
    """The manifest carries the sweep config, digests and per-model entries."""
    manifest = cast(dict[str, Any], probe_all_models(names=["ThetaNeuron", "DendriticNMDANeuron"]))
    assert manifest["schema_version"] == "studio.behavior-probe.v1"
    assert tuple(manifest["sweep"]["currents"]) == BEHAVIOR_SWEEP_CURRENTS
    assert len(manifest["sweep_sha256"]) == 64
    assert len(manifest["result_sha256"]) == 64
    assert set(manifest["models"]) == {"ThetaNeuron", "DendriticNMDANeuron"}
    assert manifest["models"]["DendriticNMDANeuron"]["drivable"] is False


def test_behavior_tags_for_reads_manifest_entry() -> None:
    """The helper extracts a model's recorded tags and is empty for unknowns."""
    manifest = probe_all_models(names=["ThetaNeuron"])
    assert behavior_tags_for("ThetaNeuron", manifest)
    assert behavior_tags_for("NoSuchModel", manifest) == ()


def test_the_manifest_does_not_depend_on_the_number_of_processes() -> None:
    """Two processes give the manifest of one, also for a model that draws at random."""
    names = ["ThetaNeuron", "SCStochasticRateAdaptationNeuron", "TrueNorthNeuron"]
    manifest = cast(dict[str, Any], probe_all_models(names=names, jobs=2))
    assert manifest == probe_all_models(names=names)
    assert manifest["models"]["SCStochasticRateAdaptationNeuron"]["stochastic"] is True


def test_new_measurements_take_the_place_of_the_recorded_ones() -> None:
    """Renewing one model gives the manifest that a measurement of all models gives."""
    everything = probe_all_models(names=["ThetaNeuron", "WilsonCowanUnit"])
    recorded = cast(dict[str, Any], probe_all_models(names=["ThetaNeuron", "WilsonCowanUnit"]))
    recorded["models"]["ThetaNeuron"] = {"behavior_tags": ["quiescent"]}
    renewed = renew_behavior_evidence(recorded, probe_all_models(names=["ThetaNeuron"]))
    assert renewed == everything


def test_measurements_of_another_sweep_are_not_mixed_in() -> None:
    """Refuse to put entries of two sweeps under one description of the sweep."""
    recorded = probe_all_models(names=["ThetaNeuron"], currents=(0.0, 1.0))
    with pytest.raises(ValueError, match="another sweep_sha256; measure every model again"):
        renew_behavior_evidence(recorded, probe_all_models(names=["ThetaNeuron"]))
