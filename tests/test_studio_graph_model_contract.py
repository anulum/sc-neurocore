# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — What a population of one model may be given

"""An editor driven by a contract is only as honest as the contract it reads.

The canvas creates a population with a model's defaults and then has to let a
user change them. It cannot do that from a list of names: which constructor
fields are numerically overridable, their kind, their default, and the reason
each other field is not an input are all decided by the run contract. A browser
that guessed would be a second implementation of it, free to drift from the one
that validates the graph.

The failure these cases exist to prevent is subtler than a wrong list: a
contract that offers a field the graph then refuses. ``dt`` is overridable on
the class and refused as an override by the run contract, so a contract that
simply reported the class's overridable fields would have offered an input that
is rejected every time it is used.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
from starlette.testclient import TestClient

from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.model_run_contract import DT_OVERRIDE_REASON
from sc_neurocore.studio.model_simulate import simulate_model
from sc_neurocore.studio.network_graph import (
    POPULATION_MODEL_CONTRACT_VERSION,
    ModelDiscoveryError,
    available_models,
    envelope_to_graph,
    graph_to_envelope,
    population_model_admission,
    population_model_contract,
)
from sc_neurocore.studio.network_graph_spec import graph_issues, resolve_graph

MODEL = "SCLapicqueLIFNeuron"


@pytest.fixture
def client() -> Iterator[TestClient]:
    """Provide the real Studio API for graph validation and simulation."""
    with TestClient(
        create_app(), base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}
    ) as test_client:
        yield test_client


def graph_with(params: dict[str, Any]) -> dict[str, Any]:
    """Return a one-population graph carrying ``params``."""
    return {
        "dt": 0.1,
        "duration": 100.0,
        "populations": [
            {
                "count": 10,
                "drive": {"kind": "none"},
                "id": "p1",
                "label": "p1",
                "model": MODEL,
                "neuron_type": "excitatory",
                "params": params,
                "position": {"x": 0, "y": 0},
                "type": "population",
            }
        ],
        "projections": [],
        "seed": 42,
    }


class TestWhatTheContractStates:
    """Population-model input kinds, defaults and stable editor ordering."""

    def test_it_carries_its_own_version(self) -> None:
        """Identify the population input contract with its declared schema version."""
        contract = population_model_contract(MODEL)

        assert contract is not None
        assert contract["schema_version"] == POPULATION_MODEL_CONTRACT_VERSION
        assert contract["model"] == MODEL

    def test_every_parameter_carries_its_kind_and_default(self) -> None:
        """Describe each offered population parameter with its kind and default."""
        contract = population_model_contract(MODEL)

        assert contract is not None
        assert contract["parameters"]
        for parameter in contract["parameters"]:
            assert set(parameter) == {"default", "kind", "name"}
            assert parameter["kind"] in ("float", "int")

    def test_parameters_are_ordered_so_an_editor_is_stable(self) -> None:
        """Keep population parameter ordering deterministic for an editor."""
        contract = population_model_contract(MODEL)

        assert contract is not None
        names = [parameter["name"] for parameter in contract["parameters"]]
        assert names == sorted(names)

    def test_it_names_the_drive_parameter_the_protocol_delivers_through(self) -> None:
        """Identify the numeric parameter through which a protocol supplies drive."""
        contract = population_model_contract(MODEL)

        assert contract is not None
        assert contract["drive"]["kind"] == "float"
        assert isinstance(contract["drive"]["parameter"], str)
        assert contract["drive"]["parameter"]

    def test_a_field_that_is_not_an_input_says_why(self) -> None:
        """Explain why a model field is excluded from population inputs."""
        contract = population_model_contract(MODEL)

        assert contract is not None
        reasons = {entry["name"]: entry["reason"] for entry in contract["unsupported"]}
        assert reasons
        assert all(reason for reason in reasons.values())


class TestTheContractMatchesWhatTheGraphAccepts:
    """Agreement between offered population inputs and graph admission."""

    def test_every_offered_parameter_is_accepted_by_the_graph(self) -> None:
        """The point of the contract: nothing it offers is refused on use."""
        contract = population_model_contract(MODEL)

        assert contract is not None
        for parameter in contract["parameters"]:
            value = parameter["default"] if parameter["default"] is not None else 1.0
            issues = graph_issues(graph_with({parameter["name"]: value}))
            assert issues == [], (parameter, [issue.message for issue in issues])

    def test_dt_is_not_offered_and_says_why_in_the_run_contract_s_own_words(self) -> None:
        """Keep the graph time step outside population parameters with its stated reason."""
        contract = population_model_contract(MODEL)

        assert contract is not None
        assert "dt" not in [parameter["name"] for parameter in contract["parameters"]]
        reasons = {entry["name"]: entry["reason"] for entry in contract["unsupported"]}
        assert reasons["dt"] == DT_OVERRIDE_REASON

    def test_the_graph_refuses_dt_with_that_same_reason(self) -> None:
        """One wording, so the contract and the refusal cannot drift apart."""
        issues = graph_issues(graph_with({"dt": 0.5}))

        assert [issue.field for issue in issues] == ["populations[0].params.dt"]
        assert DT_OVERRIDE_REASON in issues[0].message

    def test_a_field_the_contract_does_not_offer_is_refused_by_the_graph(self) -> None:
        """Locate an undeclared population parameter when graph validation refuses it."""
        issues = graph_issues(graph_with({"not_a_parameter": 1.0}))

        assert [issue.field for issue in issues] == ["populations[0].params.not_a_parameter"]

    def test_inherited_fields_the_constructor_does_not_take_are_not_offered(self) -> None:
        """The Lapicque subclass narrows its parent's fields; the contract follows it."""
        contract = population_model_contract(MODEL)

        assert contract is not None
        offered = {parameter["name"] for parameter in contract["parameters"]}
        reasons = {entry["name"]: entry["reason"] for entry in contract["unsupported"]}
        for name in ("capacitance", "polarization_resistance", "series_resistance"):
            assert name not in offered
            assert reasons[name] == "inherited field this model's constructor does not take"
            issues = graph_issues(graph_with({name: 1.0}))
            assert [issue.field for issue in issues] == [f"populations[0].params.{name}"]

    def test_values_each_in_range_that_no_model_accepts_are_refused_before_running(
        self, client: TestClient
    ) -> None:
        """A threshold below the resting potential passes every per-field check."""
        graph = graph_with({"v_rest": 2.0, "v_threshold": 1.0})
        issues = graph_issues(graph)

        assert [issue.field for issue in issues] == ["populations[0].params"]
        assert issues[0].message == (
            "Population p1 parameters: the model cannot accept these parameters"
        )
        body = client.post("/api/graph/simulate", json=graph).json()
        assert body["success"] is False
        assert body["errors"] == [issues[0].message]

    def test_a_model_whose_timestep_range_excludes_the_graph_dt_is_refused(self) -> None:
        """Refuse model parameters incompatible with the graph time step."""
        graph = graph_with({})
        graph["populations"][0]["model"] = "NMDANeuron"
        issues = graph_issues(graph)

        assert [issue.field for issue in issues] == ["populations[0].params"]
        assert issues[0].message == (
            "Population p1 parameters: the model cannot accept these parameters"
        )


class TestAModelThatCannotFormAPopulation:
    """Catalogue admission and missing contracts for unsupported populations."""

    def test_it_has_no_contract_rather_than_an_empty_one(self) -> None:
        """An empty contract would read as a model with no parameters."""
        refused = [
            name
            for name in ("AkidaNeuron", "LoihiNeuron", "not-a-model")
            if population_model_admission(name) is not None
        ]
        assert refused, "no inadmissible model to check"
        for name in refused:
            assert population_model_contract(name) is None

    def test_every_admissible_model_has_a_contract(self) -> None:
        """Require an input contract for each model admitted as a population."""
        for name in available_models():
            assert population_model_contract(name) is not None, name


class TestOverHttp:
    """Population input contracts as served by the actual Studio API."""

    def test_the_route_answers_the_contract(self, client: TestClient) -> None:
        """Serve the same population contract which the model adapter declares."""
        response = client.get(f"/api/graph/models/{MODEL}")

        assert response.status_code == 200
        assert response.json() == population_model_contract(MODEL)

    def test_a_model_that_cannot_form_a_population_answers_404(self, client: TestClient) -> None:
        """Return the declared missing-contract response for an unsupported model."""
        response = client.get("/api/graph/models/AkidaNeuron")

        assert response.status_code == 404

    def test_an_unknown_name_answers_404_without_a_path(self, client: TestClient) -> None:
        """Refuse an unknown catalogue name without exposing a filesystem path."""
        response = client.get("/api/graph/models/not-a-model")

        assert response.status_code == 404
        assert "/" not in response.json()["detail"].replace("'not-a-model'", "")

    def test_the_listing_and_the_contract_agree(self, client: TestClient) -> None:
        """Keep the model listing consistent with available HTTP input contracts."""
        listed = client.get("/api/graph/models").json()

        assert listed
        for name in listed[:5]:
            assert client.get(f"/api/graph/models/{name}").status_code == 200


@pytest.mark.parametrize(
    ("model", "dt", "current", "reason"),
    [
        ("ThresholdLinearRateNeuron", 0.1, 10.0, "binary"),
        ("AmariNeuralField", 0.5, 1.0, "binary"),
        ("LeakyCompeteFireNeuron", 1.0, 15.0, "binary"),
        ("ComplementaryLIFNeuron", 1.0, -0.6, "signed"),
        ("SCSigmaDeltaAccumulatorNeuron", 0.1, -0.6, "signed"),
        ("RallCableNeuron", 0.1, 1.0, "scalar membrane"),
        ("GalvesLocherbachNeuron", 1.0, 0.0, "random"),
    ],
)
def test_saved_population_cannot_lose_events_or_invent_spikes(
    client: TestClient, model: str, dt: float, current: float, reason: str
) -> None:
    """Reject incompatible saved models before simulation, job admission or export."""
    graph = graph_with({})
    graph.update(dt=dt, duration=10.0)
    graph["populations"][0].update(
        model=model, count=1, drive={"kind": "constant", "current": current}
    )
    response = client.post("/api/graph/validate", json=graph)
    assert response.status_code == 200
    issues = response.json()["issues"]
    assert len(issues) == 1
    assert issues[0]["field"] == "populations[0].model"
    message = issues[0]["message"]
    assert model in message and reason in message
    refusal = population_model_admission(model)
    assert refusal is not None and refusal in message
    assert client.get(f"/api/graph/models/{model}").status_code == 404
    simulation = client.post("/api/graph/simulate", json=graph)
    assert simulation.status_code == 200
    assert simulation.json() == {"success": False, "errors": [message]}
    job = client.post("/api/graph/jobs/validate", json=graph)
    assert job.status_code == 422
    assert job.json()["detail"] == {
        "error": "graph_rejected",
        "field": "populations[0].model",
        "reason": message,
    }
    submitted = client.post("/api/graph/jobs", json=graph)
    assert submitted.status_code == 422
    assert submitted.json() == job.json()
    assert client.get("/api/graph/jobs").json()["jobs"] == []
    saved = {
        "dt": dt,
        "duration": 10.0,
        "nodes": {"p1": {"type": model, "count": 1}},
        "edges": [],
    }
    restored = client.post("/api/graph/import-nir", json=saved)
    assert restored.status_code == 422
    assert refusal in restored.json()["detail"]["reason"]
    exported = client.post("/api/graph/export-nir", json=graph)
    assert exported.status_code == 422
    assert reason in exported.json()["detail"]["reason"]


def test_picker_only_offers_models_with_an_executable_clock(client: TestClient) -> None:
    """A missing timebase may not leave an unusable model in the population menu."""
    response = client.get("/api/graph/models")
    assert response.status_code == 200
    models = response.json()
    assert "LearnableNeuronModel" not in models
    assert "ThresholdLinearRateNeuron" not in models
    assert "RallCableNeuron" not in models
    assert "ComplementaryLIFNeuron" not in models
    assert "SigmaDeltaNeuron" in models
    assert "timestep profile" in str(population_model_admission("LearnableNeuronModel"))
    assert client.get("/api/graph/models/LearnableNeuronModel").status_code == 404


def test_host_inventory_intersects_the_executable_population_menu(client: TestClient) -> None:
    """Keep catalogue order and never widen a host's selection or change the global menu."""
    before = client.get("/api/graph/models").json()
    inventory = ["SigmaDeltaNeuron", "ThresholdLinearRateNeuron", MODEL, MODEL, "host-only"]
    assert available_models(candidates=iter(inventory)) == [MODEL, "SigmaDeltaNeuron"]
    assert available_models(candidates=MODEL) == [MODEL]
    assert client.get("/api/graph/models").json() == before


@pytest.mark.parametrize(
    "inventory",
    [[], ["ThresholdLinearRateNeuron", "RallCableNeuron"], "not-SCLapicqueLIFNeuron"],
)
def test_incompatible_host_inventory_cannot_fall_back_to_local_models(
    inventory: list[str] | str,
) -> None:
    """An empty intersection must stop a host before it creates an unusable graph."""
    with pytest.raises(ModelDiscoveryError, match="no admissible models"):
        available_models(candidates=inventory)


def test_binary_population_preserves_the_single_neuron_spike_train(client: TestClient) -> None:
    """Compare every population event with the native trace on the same clock."""
    graph = graph_with({})
    graph["duration"] = 10.0
    graph["populations"][0].update(count=1, drive={"kind": "constant", "current": 20.0})
    native = simulate_model(MODEL, current=20.0, dt=0.1, duration=10.0, use_fast_path=False)
    assert native["spike_count"] == 9
    response = client.post("/api/graph/simulate", json=graph)
    assert response.status_code == 200
    result = response.json()
    assert result["success"] is True
    assert result["n_steps"] == native["n_steps"] == 100
    assert result["n_spikes"] == native["spike_count"]
    assert result["spike_neurons"] == [0] * 9
    assert result["spike_times"] == pytest.approx([step * 0.1 for step in native["spikes"]])


def test_population_restore_retains_a_deliberately_blank_label() -> None:
    """A blank display label must survive saving without changing the graph digest."""
    graph = graph_with({})
    graph["populations"][0]["label"] = ""
    before = resolve_graph(graph)
    saved = graph_to_envelope(graph)
    restored = envelope_to_graph(saved)
    assert restored["populations"][0]["label"] == ""
    assert resolve_graph(restored).to_public_dict() == before.to_public_dict()
    del graph["populations"][0]["label"]
    anonymous = envelope_to_graph(graph_to_envelope(graph))
    assert anonymous["populations"][0]["label"] == "p1"


def test_a_renamed_legacy_projection_cannot_silently_duplicate_events(client: TestClient) -> None:
    """Two copies of one invalid legacy edge ID must still be rejected as duplicates."""
    edge = {"id": "axons 1", "source": "first", "target": "second"}
    saved = {"nodes": {"first": {"count": 1}, "second": {"count": 1}}, "edges": [edge, edge]}
    result = client.post("/api/graph/import-nir", json=saved)
    assert result.status_code == 422
    assert "Projection proj_0 id is duplicated" in result.json()["detail"]["reason"]


def test_population_import_reports_a_malformed_label(client: TestClient) -> None:
    """Keep an invalid saved label distinguishable from an absent one."""
    saved = {"nodes": {"source": {"count": 1, "label": 7}}, "edges": []}
    response = client.post("/api/graph/import-nir", json=saved)
    assert response.status_code == 422
    assert "Population source label must be a string" in response.json()["detail"]["reason"]
