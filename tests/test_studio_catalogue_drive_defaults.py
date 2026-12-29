# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio catalogue launch drive

"""Verify the catalogue drive through simulation, process jobs and replay."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from sc_neurocore.neurons.models.aihara_map_neuron import AiharaMapNeuron
from sc_neurocore.neurons.models.brunel_wang import BrunelWangNeuron
from sc_neurocore.neurons.models.cazelles_map import CazellesMapNeuron
from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.models import simulate_model
from sc_neurocore.studio.platform import StudioRuntimeSettings
from sc_neurocore.studio.replay_pack import build_replay_pack, replay_pack
from tests.test_studio_analysis_jobs import _poll_job_completed
from tools.host_limits import time_limit

MODEL = "CazellesMapNeuron"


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
    request = {"name": name, "dt": detail["dt"], "duration": 3.0, "current": 1}
    response = client.post("/api/models/simulate", json=request)
    assert response.status_code == 200, response.text
    assert response.json()["effective_inputs"]["dt_source"] == "model_attribute"
    assert response.json()["n_steps"] == 3
    rejected = client.post("/api/models/simulate", json={**request, "dt": 0.1})
    assert rejected.status_code == 422
    assert rejected.json()["detail"]["field"] == "dt"


@pytest.mark.parametrize("name_field", ["name", "model_name"])
def test_cazelles_launch_matches_the_unforced_model(client: TestClient, name_field: str) -> None:
    """Run the unforced map through both HTTP request name forms and Python."""
    detail = client.get(f"/api/models/{MODEL}")
    assert detail.status_code == 200, detail.text
    assert detail.json()["default_current"] == 0.0
    assert detail.json()["dt"] == 0.1
    request: dict[str, str | float] = {name_field: MODEL, "duration": 1.0}
    if name_field == "model_name":
        request["dt"] = detail.json()["dt"]
    response = client.post("/api/models/simulate", json=request)
    assert response.status_code == 200, response.text
    actual = response.json()
    assert actual["n_steps"] == 10

    model = CazellesMapNeuron()
    expected = []
    for _ in range(10):
        model.step(0.0)
        expected.append(model.x)
    library = simulate_model(MODEL, duration=1.0, current=None, use_fast_path=False)
    for result in (actual, library):
        assert result["raw"]["drive"] == [0.0] * 10
        assert result["raw"]["states"]["x"] == pytest.approx(expected)
        assert result["final_state"]["x"] == pytest.approx(expected[-1])


def test_explicit_currents_and_other_models_keep_their_request(client: TestClient) -> None:
    """Keep an explicitly forced map and the ordinary catalogue fallback distinct."""
    base = {"name": MODEL, "duration": 0.1}
    response = client.post(
        "/api/compare",
        json={
            "config_a": {**base, "current": 0.01},
            "config_b": {"name": "GatedLIFNeuron", "duration": 1.0},
        },
    )
    assert response.status_code == 200, response.text
    result = response.json()
    reference = CazellesMapNeuron()
    reference.step(0.01)
    assert result["a"]["raw"]["drive"] == [0.01]
    assert result["a"]["final_state"]["x"] == pytest.approx(reference.x)
    assert result["b"]["raw"]["drive"] == [10.0]

    refused = client.post("/api/models/simulate", json={**base, "current": 10})
    assert refused.status_code == 422
    assert refused.json()["detail"]["error"] == "model_simulation_failed"
    assert refused.json()["detail"]["step"] == 0


def test_the_general_drive_makes_the_brunel_wang_cell_fire(client: TestClient) -> None:
    """Launch the cell with no stated current: the general drive of 10 is a gate in its range."""
    response = client.post(
        "/api/models/simulate", json={"name": "BrunelWangNeuron", "duration": 50.0, "dt": 0.1}
    )
    assert response.status_code == 200, response.text
    reference = BrunelWangNeuron()
    events = [step for step in range(500) if reference.step(10.0)]
    assert events and response.json()["spike_count"] == len(events)


def test_process_job_uses_the_catalogue_launch_current(client: TestClient) -> None:
    """Carry the chosen current across admission and a real worker process."""
    admitted = client.post(
        "/api/analysis/jobs",
        json={
            "analysis": "simulate",
            "payload": {"name": MODEL, "duration": 1.0},
        },
    )
    assert admitted.status_code == 200, admitted.text
    completed = _poll_job_completed(
        client, admitted.json()["status_route"], timeout_s=time_limit(300)
    )
    assert completed["execution_model"] == "process"
    assert completed["result"]["raw"]["drive"] == [0.0] * 10
    expected = simulate_model(MODEL, duration=1.0, current=0.0, use_fast_path=False)
    assert completed["result"]["raw"]["states"]["x"] == expected["raw"]["states"]["x"]


def test_replay_seals_default_current_and_preserves_an_old_implicit_drive(
    client: TestClient,
) -> None:
    """Replay the actual legacy unsealed request and the newly pinned drive."""
    request = {"name": MODEL, "duration": 1.0}
    response = client.post("/api/export/replay-pack", json={"mode": "model", **request})
    assert response.status_code == 200, response.text
    for pack in (response.json(), build_replay_pack(request)):
        assert pack["request"]["current"] == 0.0
        assert pack["experiment"]["protocol"]["current"] == 0.0
        assert replay_pack(pack)["verdict"] == "match"

    previous = Path(__file__).parent / "fixtures" / "studio_cazelles_legacy_current.json"
    pack = json.loads(previous.read_text())
    assert "current" not in pack["request"]
    assert pack["experiment"]["protocol"]["current"] == 10.0
    assert replay_pack(pack, allow_runtime_drift=True)["verdict"] == "match"


@pytest.mark.parametrize(
    ("name", "drive", "duration"),
    [
        ("MATNeuron", 0.7, 5.0),
        ("NonResettingLIFNeuron", 0.7, 5.0),
    ],
)
def test_launch_drive_survives_the_previous_failure_and_replays(
    client: TestClient, name: str, drive: float, duration: float
) -> None:
    """Cross the old failure step, compare membrane samples and keep explicit edits."""
    request = {"name": name, "duration": duration}
    detail = client.get(f"/api/models/{name}").json()
    assert detail["default_current"] == drive
    result = client.post("/api/models/simulate", json=request)
    assert result.status_code == 200, result.text
    raw = result.json()["raw"]
    reference = simulate_model(name, current=drive, duration=duration, use_fast_path=False)
    assert raw["drive"] == [drive] * round(duration / detail["dt"])
    assert raw["states"]["v"] == pytest.approx(reference["raw"]["states"]["v"])
    assert raw["spike_indices"] == reference["raw"]["spike_indices"]
    pack = build_replay_pack(request)
    assert pack["request"]["current"] == drive
    assert replay_pack(pack)["verdict"] == "match"
    explicit = client.post("/api/models/simulate", json={**request, "current": 10.0})
    assert explicit.status_code == 422
    assert explicit.json()["detail"]["step"] == 2553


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


@pytest.mark.parametrize("name", ["HuberBraunNeuron", "StochasticIFNeuron"])
def test_catalogue_noise_replays_from_its_own_integer_seed(client: TestClient, name: str) -> None:
    """Replay the full voltage trace after a different experiment consumed draws."""
    url = "/api/models/simulate"
    request = {"name": name, "duration": 10.0, "current": 0.5}
    implicit = client.post(url, json=request)
    assert implicit.status_code == 422
    assert implicit.json()["detail"]["field"] == "seed"
    first = client.post(url, json={**request, "seed": 0})
    assert first.status_code == 200, first.text
    other = client.post(url, json={**request, "seed": 314159})
    assert other.status_code == 200, other.text
    voltages = first.json()["raw"]["states"]["v"]
    assert voltages != other.json()["raw"]["states"]["v"]
    pack = build_replay_pack({**request, "trial": "fresh"})
    assert pack["experiment"]["randomness"]["kind"] == "seeded-model"
    assert pack["request"]["seed"] == pack["experiment"]["randomness"]["seed"]
    assert replay_pack(pack)["verdict"] == "match"
    repeated = client.post(url, json={**request, "seed": 0})
    assert repeated.json()["raw"]["states"]["v"] == voltages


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
