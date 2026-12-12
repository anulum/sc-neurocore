# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Native catalogue clocks and graph admission

"""Verify real model sample clocks through selection, simulation, graphs and replay."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from sc_neurocore.neurons.models.aihara_map_neuron import AiharaMapNeuron
from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.models import simulate_model
from sc_neurocore.studio.platform import StudioRuntimeSettings
from sc_neurocore.studio.replay_pack import build_replay_pack, replay_pack


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    """Start the actual Studio routes and distinct durable job storage."""
    app = create_app(StudioRuntimeSettings(job_root_path=str(tmp_path / "jobs")))
    with TestClient(app, base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}) as http:
        yield http


@pytest.mark.parametrize(
    "name",
    [
        "AiharaMapNeuron",
        "ChialvoMapNeuron",
        "CourageNekorkinMapNeuron",
        "IbarzTanakaMapNeuron",
        "McCullochPittsNeuron",
        "MedvedevMapNeuron",
        "NagumoSatoMapNeuron",
        "RulkovMapNeuron",
        "SCAdaptiveThresholdMapNeuron",
        "SCChaoticMapNeuron",
        "SCClippedLogisticBurstingMapNeuron",
        "SCClippedRationalRecoveryMapNeuron",
        "SCSigmaDeltaAccumulatorNeuron",
        "SCUpwardCrossingRulkovMapNeuron",
        "ThresholdLinearRateNeuron",
    ],
)
def test_selected_clock_matches_the_unbound_model_run(client: TestClient, name: str) -> None:
    """Launch each affected selection and compare all samples with automatic timing."""
    detail = client.get(f"/api/models/{name}")
    assert detail.status_code == 200, detail.text
    selected = detail.json()
    assert selected["timestep_parameter"] is None
    assert selected["clock"] == {"unit": "ms", "mode": "display"}
    request = {"model_name": name, "current": 0.0, "duration": 1.0, "dt": selected["dt"]}
    response = client.post("/api/models/simulate", json=request)
    assert response.status_code == 200, response.text
    result = response.json()
    reference = simulate_model(name, duration=1.0, current=0.0, use_fast_path=False)
    assert result["effective_inputs"]["dt_source"] == "studio_default"
    assert result["dt"] == selected["dt"] == reference["dt"] == 0.1
    assert result["n_steps"] == reference["n_steps"] == 10
    assert result["raw"] == reference["raw"]


def test_aihara_selection_replays_the_map_sequence(client: TestClient) -> None:
    """Match the selected map against three independent calls and a sealed replay."""
    name = "AiharaMapNeuron"
    detail = client.get(f"/api/models/{name}").json()
    request = {"name": name, "dt": detail["dt"], "duration": 0.3, "current": 0.125}
    response = client.post("/api/models/simulate", json=request)
    assert response.status_code == 200, response.text
    model = AiharaMapNeuron()
    expected = []
    for _ in range(3):
        model.step(0.125)
        expected.append(model.y)
    assert response.json()["raw"]["states"]["y"] == pytest.approx(expected)
    exported = client.post("/api/export/replay-pack", json={"mode": "model", **request})
    assert exported.status_code == 200, exported.text
    assert exported.json()["request"]["dt"] == 0.1
    assert replay_pack(exported.json())["verdict"] == "match"


def test_catalogue_preserves_the_fixed_integer_clock(client: TestClient) -> None:
    """Keep the fixed class clock through selection and refuse a foreign step."""
    name = "IntegerQIFNeuron"
    detail = client.get(f"/api/models/{name}").json()
    assert detail["dt"] == 1.0
    assert detail["clock"] == {"unit": "ms", "mode": "fixed"}
    request = {"name": name, "dt": detail["dt"], "duration": 3.0, "current": 1}
    response = client.post("/api/models/simulate", json=request)
    assert response.status_code == 200, response.text
    assert response.json()["effective_inputs"]["dt_source"] == "model_attribute"
    assert response.json()["n_steps"] == 3
    rejected = client.post("/api/models/simulate", json={**request, "dt": 0.1})
    assert rejected.status_code == 422
    assert rejected.json()["detail"]["field"] == "dt"


@pytest.mark.parametrize(
    ("name", "seconds", "params", "state"),
    [
        ("JansenRitUnit", 0.0001, {}, "y0"),
        ("WongWangUnit", 0.0001, {"sigma": 0.0}, "s1"),
        ("AstrocyteModel", 0.01, {}, "ca"),
        ("AstrocyteNeuron", 0.01, {}, None),
    ],
)
def test_native_seconds_are_scheduled_in_milliseconds(
    client: TestClient, name: str, seconds: float, params: dict[str, float], state: str | None
) -> None:
    """Time the actual constructor in seconds and the captured samples in milliseconds."""
    detail = client.get(f"/api/models/{name}").json()
    assert detail["dt"] == seconds
    assert detail["clock"] == {"unit": "s", "mode": "adjustable"}
    for dt in (seconds, seconds / 2):
        request = {"name": name, "duration": 5 * seconds * 1000, "params": params, "current": 0.08}
        if dt != seconds:
            request["dt"] = dt
        response = client.post("/api/models/simulate", json=request)
        assert response.status_code == 200, response.text
        result = response.json()
        count = 5 if dt == seconds else 10
        assert result["n_steps"] == count
        assert result["dt"] == pytest.approx(dt * 1000)
        assert result["effective_inputs"]["dt"] == dt
        assert result["raw"]["drive"] == [0.08] * count
        if state is not None:
            from sc_neurocore.neurons import models

            model = getattr(models, name)(dt=dt, **params)
            expected = []
            for _ in range(count):
                model.step(0.08)
                expected.append(getattr(model, state))
            assert result["raw"]["states"][state] == pytest.approx(expected)
        else:
            assert "v" in result["state_layout"]["undeclared_mutable"]


def test_wong_wang_replay_requires_a_reproducible_noise_source(client: TestClient) -> None:
    """Refuse an unrecorded global random stream before exporting experiment evidence."""
    request = {"name": "WongWangUnit", "duration": 1.0, "current": 0.08}
    for overrides in ({}, {"params": {"sigma": 0.01}}):
        response = client.post(
            "/api/export/replay-pack", json={"mode": "model", **request, **overrides}
        )
        assert response.status_code == 422
        assert response.json()["detail"]["field"] == "params.sigma"
    pack = build_replay_pack({**request, "params": {"sigma": 0.0}})
    assert pack["experiment"]["randomness"]["kind"] == "none"
    assert replay_pack(pack)["verdict"] == "match"


@pytest.mark.parametrize(
    "name", ["AstrocyteModel", "AstrocyteNeuron", "JansenRitUnit", "WongWangUnit"]
)
def test_network_refuses_a_thousandfold_clock_mismatch(name: str) -> None:
    """Keep discovery and saved graphs on the same population admission contract."""
    from sc_neurocore.studio.network_graph import create_population, population_model_admission
    from sc_neurocore.studio.network_graph_spec import GraphRejected, resolve_graph

    reason = population_model_admission(name)
    assert reason and "seconds" in reason and "milliseconds" in reason
    population = create_population(count=1, model=name)
    with pytest.raises(GraphRejected) as refused:
        resolve_graph({"populations": [population], "projections": [], "duration": 100, "dt": 0.1})
    assert refused.value.field == "populations[0].model"
    assert reason in refused.value.reason


def test_clock_controls_follow_the_model_step_contract(client: TestClient) -> None:
    """Keep a fixed macro step distinct from an editable millisecond alias."""
    macro = client.get("/api/models/HodgkinHuxleyNeuron").json()
    assert macro["clock"] == {"mode": "fixed", "unit": "ms"}
    assert macro["macro_step"] == {"sub_step_ms": 0.01, "step_ms": 1.0}
    alias = client.get("/api/models/PoissonNeuron").json()
    assert alias["clock"] == {"mode": "adjustable", "unit": "ms"}
    assert alias["timestep_parameter"] == "dt_ms"
    request = {"name": alias["name"], "current": 10, "duration": 2, "dt": 0.5, "seed": 123}
    result = client.post("/api/models/simulate", json=request)
    assert result.status_code == 200, result.text
    assert result.json()["effective_inputs"]["step_ms"] == 0.5
    assert result.json()["n_steps"] == 4
