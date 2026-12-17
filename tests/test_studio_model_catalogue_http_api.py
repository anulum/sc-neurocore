# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Focused Studio model catalogue contracts

"""Focused descriptor-backed model catalogue contracts."""

from pathlib import Path

import pytest

from starlette.testclient import TestClient
from tests.studio_linked_installation import linked_installation
from tests.studio_model_descriptor_installation import (
    ask_installation,
    installation_with_descriptors,
)
from .studio_model_catalogue_support import client as client

#: Studio modules a child installation reaches for a model's detail, laid out as
#: real copies so that the child's coverage of them counts.
_DETAIL_MODULES = ("studio/model_catalogue.py", "studio/model_introspection.py")


def test_api_models_facets_endpoint(client: TestClient) -> None:
    """Expose catalogue size and the cerebellar family through the public facets route."""
    response = client.get("/api/models/facets")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["total"] >= 150
    assert any(f["family"] == "Cerebellar" for f in body["families"])


def test_api_models_endpoint_serves_family(client: TestClient) -> None:
    """Publish model family, validation method and bounded silicon readiness labels."""
    response = client.get("/api/models")
    assert response.status_code == 200
    models = response.json()
    adex = next(m for m in models if m["name"] == "AdExNeuron")
    assert adex["family"] == "Integrate-and-Fire"
    assert adex["validation_metric"] == "parity"
    assert adex["integration_method"] == "euler"
    assert adex["terminal_silicon_tier"] == "H2"
    assert adex["terminal_reason"].startswith("Q16.16 co-simulation")
    expif = next(m for m in models if m["name"] == "ExpIFNeuron")
    assert expif["family"] == "Integrate-and-Fire"
    assert expif["validation_metric"] == "parity"


def test_api_model_detail_endpoint_serves_descriptor(client: TestClient) -> None:
    """Offer representable AdEx arithmetic and explain the overflowing Q8.8 refusal."""
    response = client.get("/api/models/AdExNeuron")
    assert response.status_code == 200
    detail = response.json()
    assert detail["category_slug"] == "integrate-and-fire"
    assert "dynamics" in detail
    configuration = detail["compile_configuration"]
    contracts = configuration.pop("numeric_contracts")
    # Q8.8 tops out below 128, so the AdEx capacitance C=200 would wrap to -56.
    assert configuration == {
        "schema_name": "adex",
        "default_integrator": "euler",
        "integrators": ["euler", "rk4"],
        "cosim_integrators": ["euler"],
        "default_q_format": "Q16.16",
        "q_formats": ["Q16.16"],
    }
    assert list(contracts) == ["Q8.8", "Q16.16"]
    refused = contracts["Q8.8"]
    assert refused["representable"] is False
    assert "parameter C=200.0 becomes -56.0" in refused["refusal"]
    offered = contracts["Q16.16"]
    assert (offered["representable"], offered["refusal"]) == (True, "")
    assert offered["bit_true_mirror"]["available"] is True
    assert offered["bit_true_mirror"]["arithmetic"]["q_format"] == "Q16.16"


def test_api_expif_detail_serves_source_receipt(client: TestClient) -> None:
    """Bind ExpIF's served dynamics to its cited source reference receipt."""
    response = client.get("/api/models/ExpIFNeuron")
    assert response.status_code == 200
    detail = response.json()
    assert detail["reproducibility"]["reference_config"].endswith(
        "reference_receipts/expif_fourcaud_trocme_2003.json"
    )
    assert "source profile" in detail["dynamics"]["v"]


def test_api_lapicque_detail_serves_source_receipt_and_h2_boundary(
    client: TestClient,
) -> None:
    """Keep the source receipt and terminal boundary in the served detail."""
    response = client.get("/api/models/LapicqueNeuron")
    assert response.status_code == 200
    detail = response.json()
    assert detail["reproducibility"]["reference_config"].endswith(
        "reference_receipts/lapicque_1907.json"
    )
    assert "first candidate" in detail["dynamics"]["excited"]
    assert detail["silicon_label"] == "H2"
    assert detail["readiness"]["terminal_silicon_tier"] == "H2"


def test_model_detail_constructor_kinds_and_derived_state(client: TestClient) -> None:
    """Keep observable Poisson RNG state out of admissible constructor overrides."""
    detail = client.get("/api/models/PoissonNeuron").json()
    assert detail["parameter_kinds"] == {"rate_hz": "float", "dt_ms": "float", "seed": "int"}
    assert detail["seed_sweep"] == {"min": 0, "max": 65535, "default": 44257}
    assert detail["timestep_parameter"] == "dt_ms"
    assert [row["name"] for row in detail["state_vars"]] == ["rng_state"]
    integer = client.get("/api/models/IntegerQIFNeuron").json()
    assert integer["parameter_kinds"]["v_threshold"] == "int"
    adex = client.get("/api/models/AdExNeuron").json()
    assert adex["parameter_kinds"]["v"] == "float"
    assert "dt" not in adex["parameter_kinds"]
    assert adex["seed_sweep"] is None


def test_wide_seed_domain_advertises_exact_plot_bounds(client: TestClient) -> None:
    """A wide-domain model without a default exposes usable chart bounds."""
    response = client.get("/api/models/SCStochasticRateAdaptationNeuron")
    assert response.status_code == 200, response.text
    assert response.json()["seed_sweep"] == {"min": 0, "max": 2**53 - 1, "default": None}


def test_served_constructor_defaults_execute_poisson_without_derived_overrides(
    client: TestClient,
) -> None:
    """Run and replay the admissible defaults exposed to the real frontend."""
    detail = client.get("/api/models/PoissonNeuron").json()
    params = {
        row["name"]: row["default"]
        for row in detail["params"] + detail["state_vars"]
        if row["name"] in detail["parameter_kinds"]
        and row["name"] not in ("seed", detail["timestep_parameter"])
    }
    body = {
        "model_name": "PoissonNeuron",
        "params": params,
        "dt": detail["dt"],
        "duration": 100,
        "current": 100,
        "seed": 123,
    }
    first = client.post("/api/models/simulate", json=body)
    assert first.status_code == 200, first.text
    replay = client.post("/api/models/simulate", json=body)
    assert replay.status_code == 200, replay.text
    assert first.json()["raw"] == replay.json()["raw"]
    assert first.json()["experiment"] == replay.json()["experiment"]
    assert "rng_state" in first.json()["raw"]["states"]
    refused = client.post(
        "/api/models/simulate",
        json={**body, "params": {**params, "rng_state": 123}},
    )
    assert refused.status_code == 422
    assert refused.json()["detail"]["field"] == "params.rng_state"


def test_descriptor_stays_browsable_when_constructor_module_is_unavailable(tmp_path: Path) -> None:
    """A real failed Python module import disables input admission, not declared state.

    The installation lacks the model's module, so importing it fails for real in
    the child, while the model's descriptor is still there to read.
    """
    source = linked_installation(
        tmp_path / "installation",
        real_files=["neurons/model_catalogue.py", *_DETAIL_MODULES],
        withheld=["neurons/models/poisson.py"],
    )
    assert not (source / "sc_neurocore" / "neurons" / "models" / "poisson.py").exists()
    answer = ask_installation(source, "/api/models/PoissonNeuron", tmp_path / "storage")
    assert answer["status"] == 200, answer
    detail = answer["body"]
    assert detail["parameter_kinds"] is None
    assert detail["timestep_parameter"] is None
    assert detail["state_vars"][0]["name"] == "rng_state"


def test_missing_descriptor_still_reports_real_constructor_inputs(tmp_path: Path) -> None:
    """The public introspection fallback retains writable initial state and numeric kinds.

    The installation's own copy of the AdEx descriptor is removed, so the real
    reader finds no file.
    """
    source, descriptor = installation_with_descriptors(
        tmp_path / "installation", "AdExNeuron", real_files=_DETAIL_MODULES
    )
    descriptor.unlink()
    answer = ask_installation(source, "/api/models/AdExNeuron", tmp_path / "storage")
    assert answer["status"] == 200, answer
    detail = answer["body"]
    assert detail["metadata_state"] == "unavailable"
    assert detail["parameter_kinds"]["v"] == "float"
    assert detail["parameter_kinds"]["tau_w"] == "float"
    assert detail["timestep_parameter"] == "dt"
    assert "dt" not in detail["parameter_kinds"]


@pytest.mark.parametrize(
    "name",
    [
        "AdaptiveThresholdMoENeuron",
        "AkidaNeuron",
        "DifferentiableSurrogateNeuron",
        "GLMNeuron",
        "GammaRenewalNeuron",
        "InhomogeneousPoissonNeuron",
        "LearnableNeuronModel",
        "Loihi2Neuron",
        "LoihiCUBANeuron",
        "ParallelSpikingNeuron",
        "SCResettingParallelSpikingNeuron",
        "SiegertTransferFunction",
        "SpiNNaker2Neuron",
        "TrueNorthNeuron",
        "TwoCompartmentLIFNeuron",
    ],
)
def test_untimed_models_stay_browsable_and_refuse_simulation(client: TestClient, name: str) -> None:
    """Expose all fifteen real untimed models without admitting an unverifiable run."""
    response = client.get(f"/api/models/{name}")
    assert response.status_code == 200, response.text
    detail = response.json()
    assert detail["name"] == name
    assert detail["state_vars"] or detail["params"]
    assert detail["parameter_kinds"] is None
    assert detail["timestep_parameter"] is None
    refused = client.post("/api/models/simulate", json={"model_name": name})
    assert refused.status_code == 422, refused.text
    assert refused.json()["detail"] == {
        "error": "invalid_model_input",
        "model": name,
        "field": "dt",
        "reason": "model timestep profile is unavailable or invalid",
    }


def test_untimed_model_without_descriptor_stays_browsable(tmp_path: Path) -> None:
    """Retain real introspected fields when both descriptor and clock are absent.

    The installation's own copy of the GLM descriptor is removed, so the real
    reader finds no file.
    """
    source, descriptor = installation_with_descriptors(
        tmp_path / "installation", "GLMNeuron", real_files=_DETAIL_MODULES
    )
    descriptor.unlink()
    answer = ask_installation(source, "/api/models/GLMNeuron", tmp_path / "storage")
    assert answer["status"] == 200, answer
    detail = answer["body"]
    assert detail["name"] == "GLMNeuron"
    assert detail["metadata_state"] == "unavailable"
    assert detail["state_vars"] or detail["params"]
    assert detail["parameter_kinds"] is None
    assert detail["timestep_parameter"] is None
