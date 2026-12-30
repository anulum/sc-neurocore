# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio analysis parameter admission tests

"""Follow analysis admission through the real direct, stream and job interfaces."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from pathlib import Path
from types import FrameType
from typing import Any

import pytest
from httpx2 import Response
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from sc_neurocore.neurons.models.poisson import PoissonNeuron
from sc_neurocore.studio.api.analysis_jobs import validate_analysis_job_request
from sc_neurocore.studio.api.schemas import AnalysisJobRequest
from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.experiment_spec import ExperimentRejected
from sc_neurocore.studio.platform import StudioRuntimeSettings
from tests.test_studio_analysis_jobs import _poll_job_completed
from tools.host_limits import time_limit


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    """Start the real API and job ledger with isolated storage."""
    settings = StudioRuntimeSettings(job_root_path=str(tmp_path / "jobs"))
    with TestClient(
        create_app(settings),
        base_url="http://127.0.0.1:8001",
        headers={"Origin": "http://127.0.0.1:5173"},
    ) as studio:
        yield studio


MODEL = {
    "model_name": "QuantumInspiredLIFNeuron",
    "duration": 64.0,
    "dt": 1.0,
    "current": 1.25,
}
ADMISSION_SURFACES = [
    ("fi_curve", "/api/fi-curve", {"i_min": 0, "i_max": 2, "i_steps": 2}),
    (
        "bifurcation",
        "/api/bifurcation",
        {"sweep_param": "theta", "sweep_min": 0.4, "sweep_max": 0.8, "sweep_steps": 5},
    ),
    ("sensitivity", "/api/sensitivity", {}),
    ("frequency_response", "/api/freq-response", {"freq_min": 10, "freq_max": 40, "n_freqs": 3}),
]


def _job_status(client: TestClient) -> dict[str, Any]:
    """Read public job counts to detect any admission or started worker."""
    r = client.get("/api/studio/jobs/status")
    assert r.status_code == 200, r.text
    return dict(r.json())


@pytest.mark.parametrize(("operation", "route", "overrides"), ADMISSION_SURFACES)
@pytest.mark.parametrize("token", ["true", '"73"', "1e309"], ids=["boolean", "string", "overflow"])
def test_parameter_override_requires_a_finite_json_number(
    client: TestClient, operation: str, route: str, overrides: dict[str, Any], token: str
) -> None:
    """Refuse seed coercion and non-finite numbers before any measurement or queue entry."""
    config = {**MODEL, **overrides, "params": {"seed": "__parameter_token__", "tau": 20}}
    before = _job_status(client)
    envelope = json.dumps(config).replace('"__parameter_token__"', token)
    headers = {"Content-Type": "application/json"}

    response = client.post(route, content=envelope, headers=headers)
    assert response.status_code == 422, response.text[:600]
    assert any(
        error["loc"][:3] == ["body", "params", "seed"] for error in response.json()["detail"]
    )

    if operation != "frequency_response":
        ordinary = '{"analysis":' + json.dumps(operation) + ',"payload":' + envelope + "}"
        hosted = '{"operation":' + json.dumps(operation) + ',"request":' + envelope + "}"
        direct_job = client.post("/api/analysis/jobs", content=ordinary, headers=headers)
        assert direct_job.status_code == 422, direct_job.text
        first = response.json()["detail"][0]
        assert direct_job.json()["detail"] == {
            "error": "invalid_analysis_payload",
            "field": ".".join(first["loc"][1:]),
            "reason": first["msg"],
        }

        host_job = client.post("/api/studio/host-jobs", content=hosted, headers=headers)
        assert host_job.status_code == 422, host_job.text

    assert _job_status(client) == before


SEED_SWEEPS = [
    (
        "bifurcation",
        {
            **MODEL,
            "sweep_param": "seed",
            "sweep_min": 71,
            "sweep_max": 75,
            "sweep_steps": 5,
        },
        999,
    ),
    (
        "heatmap",
        {
            **MODEL,
            "model_name": "PoissonNeuron",
            "current": -1.0,
            "param_x": "seed",
            "x_min": 71,
            "x_max": 73,
            "x_steps": 3,
            "param_y": "rate_hz",
            "y_min": 50,
            "y_max": 250,
            "y_steps": 3,
        },
        0,
    ),
]


@pytest.mark.parametrize(("operation", "config", "legacy_seed"), SEED_SWEEPS)
@pytest.mark.parametrize("transport", ["http", "job", "host"])
def test_seed_axis_refuses_a_competing_constructor_seed(
    client: TestClient, operation: str, config: dict[str, Any], legacy_seed: int, transport: str
) -> None:
    """An explicitly supplied constructor seed cannot be overwritten by a sweep coordinate."""
    body = {**config, "params": {"seed": legacy_seed}}
    before = _job_status(client)
    if transport == "job":
        response = client.post("/api/analysis/jobs", json={"analysis": operation, "payload": body})
    elif transport == "host":
        response = client.post(
            "/api/studio/host-jobs", json={"operation": operation, "request": body}
        )
    else:
        response = client.post(f"/api/{operation}", json=body)
    assert response.status_code == 422, response.text[:600]
    detail = response.json()["detail"]
    assert detail["field"] == "seed"
    assert "a seed axis cannot be combined" in detail["reason"]
    assert _job_status(client) == before


def test_streamed_heatmap_refuses_a_competing_seed_before_progress(client: TestClient) -> None:
    """The actual socket returns a terminal refusal before the first cell."""
    _, config, legacy_seed = SEED_SWEEPS[1]
    with client.websocket_connect(
        "ws://127.0.0.1:8001/ws/progress", headers={"origin": "http://127.0.0.1:8001"}
    ) as socket:
        socket.send_json({"op": "heatmap", "config": {**config, "params": {"seed": legacy_seed}}})
        frame = socket.receive_json()
        assert frame["type"] == "error", frame
        with pytest.raises(WebSocketDisconnect) as closed:
            socket.receive_json()
        assert closed.value.code == 1008
    assert frame["detail"]["field"] == "seed"
    assert "a seed axis cannot be combined" in frame["detail"]["reason"]


def _submit(client: TestClient, transport: str, operation: str, body: dict[str, Any]) -> Response:
    """Submit the same typed experiment to the two process-job entry points."""
    if transport == "host":
        return client.post("/api/studio/host-jobs", json={"operation": operation, "request": body})
    return client.post("/api/analysis/jobs", json={"analysis": operation, "payload": body})


UNUSABLE_TRIALS = [
    (
        "simulate",
        "/api/models/simulate",
        {
            "model_name": "AdExNeuron",
            "seed": 73,
            "duration": 8,
            "dt": 0.1,
        },
    ),
    (
        "fi_curve",
        "/api/fi-curve",
        {
            "model_name": "AdExNeuron",
            "seed": 73,
            "duration": 8,
            "dt": 0.1,
            "i_min": 0,
            "i_max": 2,
            "i_steps": 2,
        },
    ),
    (
        "bifurcation",
        "/api/bifurcation",
        {
            "equations": ["dv/dt = -v + I * scale"],
            "seed": 73,
            "duration": 8,
            "dt": 0.1,
            "sweep_param": "scale",
            "sweep_min": 0.5,
            "sweep_max": 1.5,
            "sweep_steps": 5,
        },
    ),
    (
        "heatmap",
        "/api/heatmap",
        {
            **MODEL,
            "seed": 0,
            "param_x": "theta",
            "x_min": 0.4,
            "x_max": 0.8,
            "x_steps": 3,
            "param_y": "tau",
            "y_min": 10,
            "y_max": 30,
            "y_steps": 3,
        },
    ),
    (
        "sensitivity",
        "/api/sensitivity",
        {**MODEL, "seed": 73, "params": {"theta": 0.6, "seed": 72}},
    ),
    (
        "sensitivity",
        "/api/sensitivity",
        {
            "model_name": "SCStochasticRateAdaptationNeuron",
            "duration": 8,
            "dt": 1,
            "current": 40,
            "params": {"f_max": 260},
        },
    ),
]


@pytest.mark.parametrize(("analysis", "route", "body"), UNUSABLE_TRIALS)
def test_unusable_analysis_trial_is_refused_before_it_allocates_a_job(
    client: TestClient,
    analysis: str,
    route: str,
    body: dict[str, Any],
) -> None:
    """Return the same scientific reason on direct, ordinary and hosted paths."""
    before = _job_status(client)
    direct = client.post(route, json=body)
    assert direct.status_code == 422, direct.text
    detail = direct.json()["detail"]
    assert detail["error"] == "experiment_rejected" and detail["field"] == "seed"
    for transport in ("job", "host"):
        response = _submit(client, transport, analysis, body)
        assert response.status_code == 422, response.text[:480]
        assert response.json()["detail"] == detail
    assert _job_status(client) == before


@pytest.fixture
def request_process_seed_draws() -> Iterator[list[str]]:
    """Observe Python seed draws in the real HTTP server without replacing the generator.

    The server answers in threads of one pool of the process, and an earlier test may have
    started them: the observer goes to the running threads as well as to new ones.
    """
    draws: list[str] = []

    def observe(frame: FrameType, event: str, _argument: object) -> None:
        """Record only experiment seed allocation in server threads."""
        if (
            event == "call"
            and frame.f_code.co_name == "_draw_seed"
            and frame.f_globals.get("__name__") == "sc_neurocore.studio.experiment_spec"
        ):
            draws.append(threading.current_thread().name)

    previous = threading.getprofile()
    threading.setprofile_all_threads(observe)
    try:
        yield draws
    finally:
        threading.setprofile_all_threads(previous)


@pytest.mark.parametrize("transport", ["job", "host"])
@pytest.mark.parametrize(
    ("operation", "route", "body"),
    [
        (
            "simulate",
            "/api/models/simulate",
            {
                "name": "PoissonNeuron",
                "dt": 1,
                "duration": 100,
                "current": 350,
            },
        ),
        (
            "simulate",
            "/api/simulate",
            {
                "equations": ["dv/dt = -v + I + xi"],
                "dt": 0.2,
                "duration": 24,
                "current": 0.3,
            },
        ),
    ],
)
def test_fresh_simulation_job_only_draws_its_seed_in_the_worker(
    request_process_seed_draws: list[str],
    client: TestClient,
    transport: str,
    operation: str,
    route: str,
    body: dict[str, Any],
) -> None:
    """Check the server process, then replay the real worker result at the direct route."""
    fresh_body = {**body, "trial": "fresh"}
    accepted = _submit(client, transport, operation, fresh_body)
    assert accepted.status_code == 200, accepted.text
    record = _poll_job_completed(
        client, f"/api/studio/jobs/{accepted.json()['job_id']}", timeout_s=time_limit(40)
    )
    assert record["execution_model"] == "process"
    result = record["result"]
    randomness = result["experiment"]["randomness"]
    assert randomness["seed_source"] == "drawn" and randomness["effective_trial"] == "fresh"
    assert request_process_seed_draws == []

    replay = client.post(route, json={**body, "seed": randomness["seed"], "trial": "replay"})
    assert replay.status_code == 200, replay.text
    assert replay.json()["raw"] == result["raw"]
    assert replay.json()["spikes"] == result["spikes"]
    assert request_process_seed_draws == []

    control = client.post(route, json=fresh_body)
    assert control.status_code == 200, control.text
    assert control.json()["experiment"]["randomness"]["seed_source"] == "drawn"
    assert len(request_process_seed_draws) == 1


@pytest.mark.parametrize("axis", ["bifurcation", "grid-x", "grid-y"])
def test_seed_axis_supplies_the_required_constructor_seed_for_a_real_job(
    client: TestClient,
    axis: str,
) -> None:
    """Permit each axis form to seed a model that requires a replay seed."""
    body: dict[str, Any] = {
        "model_name": "SCStochasticRateAdaptationNeuron",
        "dt": 1,
        "duration": 80,
        "current": 60,
    }
    if axis == "bifurcation":
        operation = "bifurcation"
        body.update(sweep_param="seed", sweep_min=71, sweep_max=75, sweep_steps=5)
        measured_axis, expected, metric = "param_values", [71, 72, 73, 74, 75], "attractors"
    else:
        operation = "heatmap"
        seed_low, seed_high, other_low, other_high = 71, 73, 180, 300
        grid = {
            "param_x": "seed" if axis == "grid-x" else "f_max",
            "x_min": seed_low if axis == "grid-x" else other_low,
            "x_max": seed_high if axis == "grid-x" else other_high,
            "x_steps": 3,
            "param_y": "f_max" if axis == "grid-x" else "seed",
            "y_min": other_low if axis == "grid-x" else seed_low,
            "y_max": other_high if axis == "grid-x" else seed_high,
            "y_steps": 3,
        }
        body.update(grid)
        measured_axis, expected, metric = (
            ("x_values" if axis == "grid-x" else "y_values"),
            [71, 72, 73],
            "rates",
        )
    ordinary = _submit(client, "job", operation, body)
    assert ordinary.status_code == 200, ordinary.text
    record = _poll_job_completed(client, ordinary.json()["status_route"], timeout_s=time_limit(40))
    result = record["result"]
    assert result[measured_axis] == expected
    assert result["randomness"]["seed_source"] == "sweep-axis"
    assert all(row for row in result[metric])
    direct = client.post(f"/api/{operation}", json=body)
    assert direct.status_code == 200, direct.text
    assert direct.json()[metric] == result[metric]


def test_integer_drive_validation_survives_lightweight_simulation_admission(
    client: TestClient,
) -> None:
    """Retain the integral-drive constraint while a float model can go directly to the worker."""
    body = {"name": "IntegerQIFNeuron", "dt": 1, "duration": 20, "current": 1.5}
    before = _job_status(client)
    direct = client.post("/api/models/simulate", json=body)
    assert direct.status_code == 422, direct.text
    assert "requires integral current samples" in direct.json()["detail"]["reason"]
    for transport in ("job", "host"):
        refused = _submit(client, transport, "simulate", body)
        assert refused.status_code == 422, refused.text
    assert _job_status(client) == before


@pytest.mark.parametrize("operation", ["simulate", "sensitivity"])
def test_empty_authored_experiment_is_refused_before_job_allocation(
    client: TestClient, operation: str
) -> None:
    """Return the equation-field error from both job entry points without creating a row."""
    body: dict[str, Any] = {"equations": [], "duration": 8.0, "dt": 0.2}
    direct = client.post(f"/api/{operation}", json=body)
    assert direct.status_code == 422, direct.text
    detail = direct.json()["detail"]
    assert detail["field"] == "equations"
    assert detail["reason"] == "at least one equation is required"

    before = _job_status(client)
    for transport in ("job", "host"):
        refused = _submit(client, transport, operation, body)
        assert refused.status_code == 422, refused.text
        assert refused.json()["detail"] == detail
    assert _job_status(client) == before


@pytest.mark.parametrize("axis", ["sweep", "x", "y"])
@pytest.mark.parametrize(
    ("start", "stop"),
    [(1, 6), (6, 1), (1, 65537), (65537, 1), (1.5, 5.5), (5, 0.5), (1, 2**53 + 1)],
)
def test_invalid_seed_grid_is_refused_before_admission(
    client: TestClient, axis: str, start: float, stop: float
) -> None:
    """Do not reserve work or stream even one cell of an invalid seed grid."""
    operation, original, _ = SEED_SWEEPS[int(axis != "sweep")]
    body = {**original, "model_name": "PoissonNeuron"}
    if axis == "y":
        body.update(param_x="rate_hz", x_min=50, x_max=250, param_y="seed")
    body.update({f"{axis}_min": start, f"{axis}_max": stop, f"{axis}_steps": 5})
    request = AnalysisJobRequest.model_validate({"analysis": operation, "payload": body})
    with pytest.raises(ExperimentRejected) as refusal:
        validate_analysis_job_request(request)
    assert refusal.value.field == "seed"
    before = _job_status(client)
    for route, payload in (
        ("/api/analysis/jobs", {"analysis": operation, "payload": body}),
        ("/api/studio/host-jobs", {"operation": operation, "request": body}),
        (f"/api/{operation}", body),
    ):
        response = client.post(route, json=payload)
        assert response.status_code == 422, (route, response.text[:300])
        assert response.json()["detail"]["field"] == "seed"
        assert _job_status(client) == before
    if operation == "heatmap":
        with client.websocket_connect(
            "ws://127.0.0.1:8001/ws/progress", headers={"origin": "http://127.0.0.1:8001"}
        ) as socket:
            socket.send_json({"op": "heatmap", "config": body})
            frame = socket.receive_json()
            assert frame["type"] == "error", frame
            assert frame["detail"] == response.json()["detail"]
            with pytest.raises(WebSocketDisconnect) as closed:
                socket.receive_json()
            assert closed.value.code == 1008
        assert _job_status(client) == before


def test_descending_seed_grid_replays_the_same_cells_in_reverse(client: TestClient) -> None:
    """Exercise both ends of the 16-bit seed range with real catalogue runs."""
    _, original, _ = SEED_SWEEPS[1]
    body = {**original, "x_min": 0, "x_max": 65535, "x_steps": 4, "duration": 100}
    forward = client.post("/api/heatmap", json=body)
    reverse = client.post("/api/heatmap", json={**body, "x_min": 65535, "x_max": 0})
    assert forward.status_code == reverse.status_code == 200, (forward.text, reverse.text)
    rates = forward.json()["rates"]
    assert any(row != row[::-1] for row in rates)
    assert reverse.json()["rates"] == [row[::-1] for row in rates]


def test_one_cell_stream_checks_the_unused_seed_bound_and_samples_only_the_start(
    client: TestClient,
) -> None:
    """Reject an invalid far bound before progress, then replay the first cell."""
    _, grid, _ = SEED_SWEEPS[1]
    body = {**grid, "x_min": 71, "x_steps": 1, "y_steps": 1, "duration": 100}
    origin = "http://127.0.0.1:8001"
    address = "ws://127.0.0.1:8001/ws/progress"
    before = _job_status(client)
    with client.websocket_connect(address, headers={"origin": origin}) as socket:
        socket.send_json({"op": "heatmap", "config": {**body, "x_max": 65536}})
        refusal = socket.receive_json()
        assert refusal["type"] == "error", refusal
        assert refusal["detail"]["field"] == "seed"
        with pytest.raises(WebSocketDisconnect) as closed:
            socket.receive_json()
        assert closed.value.code == 1008
    with client.websocket_connect(address, headers={"origin": origin}) as socket:
        socket.send_json({"op": "heatmap", "config": {**body, "x_max": 65535}})
        expected = {"type": "progress", "step": "heatmap", "pct": 0, "msg": "Sweep 1/1"}
        updates = []
        while (frame := socket.receive_json())["type"] != "complete":
            assert frame in (expected, {"type": "heartbeat"}), frame
            updates.append(frame)
        assert updates.count(expected) == 1
        assert frame["pct"] == 100
        result = frame["result"]
        assert result["x_values"] == [71]
        assert result["y_values"] == [50]
        point = PoissonNeuron(rate_hz=50, seed=71)
        assert result["rates"] == [[10 * sum(point.step() for _ in range(100))]]
        assert result["randomness"]["seed_source"] == "sweep-axis"
        with pytest.raises(WebSocketDisconnect) as done:
            socket.receive_json()
        assert done.value.code == 1000
    assert _job_status(client) == before
