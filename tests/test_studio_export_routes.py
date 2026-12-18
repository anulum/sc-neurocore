# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio export route tests

"""Exercise SVG export and progress WebSocket adapter branches."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
from fastapi import WebSocket
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from sc_neurocore.studio.api.schemas import ModelSimulateRequest
from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform import (
    DEFAULT_STUDIO_MAX_SYNC_ANALYSIS_STEPS_PER_SIMULATION,
    StudioRuntimeSettings,
)
from sc_neurocore.studio.svg_export import traces_to_svg

_ORIGIN = "http://127.0.0.1:8001"


def _client(
    tmp_path: Path,
    *,
    enforce_route_policies: bool = False,
    max_sync_steps: int = DEFAULT_STUDIO_MAX_SYNC_ANALYSIS_STEPS_PER_SIMULATION,
) -> TestClient:
    """Return an isolated client that admits the canonical local origin."""
    application = create_app(
        StudioRuntimeSettings(
            allowed_hosts=("testserver",),
            audit_log_path=str(tmp_path / "audit" / "studio.jsonl"),
            enforce_route_policies=enforce_route_policies,
            job_root_path=str(tmp_path / "jobs"),
            max_sync_analysis_steps_per_simulation=max_sync_steps,
            websocket_allowed_origins=(_ORIGIN,),
        )
    )
    return TestClient(application, headers={"sec-fetch-site": "none"})


def _svg_oracle(client: TestClient, request: dict[str, Any]) -> str:
    """Render the scalar samples and effective clock of the ordinary model response."""
    response = client.post("/api/models/simulate", json=request)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["display"]["method"] == "identity"
    assert result["raw"]["states"] == result["states"]
    return traces_to_svg(
        time=result["time"],
        states=result["raw"]["states"],
        state_units={v["name"]: v["unit"] for v in result["state_layout"]["variables"]},
        spikes=result["raw"]["spike_indices"],
        model_name=result["model_name"],
        dt=result["dt"],
    )


def test_svg_export_applies_every_sine_request_input(tmp_path: Path) -> None:
    """The public SVG matches each normal trajectory, including a non-default frequency."""
    client = _client(tmp_path)
    inputs = {
        "name": "AdExNeuron",
        "params": {"c_m": 220.0},
        "dt": 0.1,
        "duration": 100.0,
        "current": 0.5,
        "protocol": "sine",
    }
    assert ModelSimulateRequest.model_fields.keys() == inputs.keys() | {
        "frequency_hz",
        "seed",
        "trial",
    }
    document = client.get("/openapi.json")
    assert document.status_code == 200
    content = document.json()["paths"]["/api/export/svg"]["post"]["responses"]["200"]["content"]
    assert content == {"image/svg+xml": {"schema": {"type": "string"}}}

    rendered = []
    for frequency in (10.0, 40.0):
        request = {**inputs, "frequency_hz": frequency}
        exported = client.post("/api/export/svg", json=request)
        assert exported.status_code == 200, exported.text
        assert exported.headers["content-type"] == "image/svg+xml"
        assert exported.text == _svg_oracle(client, request)
        rendered.append(exported.text)
    assert rendered[0] != rendered[1]


@pytest.mark.parametrize(("duration", "method"), [(400, "identity"), (1000, "bucket-extrema")])
def test_svg_markers_follow_raw_spike_times(tmp_path: Path, duration: int, method: str) -> None:
    """A spiking catalogue run places every exported marker on the raw experiment clock."""
    client = _client(tmp_path)
    request = {
        "name": "AdExNeuron",
        "duration": duration,
        "current": 500,
        "dt": 0.1,
        "protocol": "constant",
    }
    simulated = client.post("/api/models/simulate", json=request)
    exported = client.post("/api/export/svg", json=request)
    assert simulated.status_code == exported.status_code == 200
    result = simulated.json()
    assert result["display"]["method"] == method
    times = result["raw"]["spike_times_ms"][:200]
    assert times == [(step + 1) * result["dt"] for step in result["spikes"][:200]]
    assert times
    start, stop = result["time"][0], result["time"][-1]
    expected = [f"{60 + (time - start) * 720 / (stop - start):.1f}" for time in times]
    markers = re.findall(r'<line x1="([^"]+)" [^>]*stroke="#ff5252"', exported.text)
    assert markers == expected


def test_svg_export_replays_seeds_and_respects_fresh_trial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real stochastic traces follow their requested seed or fresh entropy draw."""
    client = _client(tmp_path)
    inputs = {"model_name": "PoissonNeuron", "params": {"rate_hz": 100.0}, "duration": 60.0}
    first_seed, next_seed = 43, 79
    replay = {**inputs, "seed": first_seed, "trial": "replay"}
    first = client.post("/api/export/svg", json=replay)
    repeat = client.post("/api/export/svg", json=replay)
    assert first.status_code == repeat.status_code == 200
    assert ">integer</text>" in first.text
    assert first.text == repeat.text == _svg_oracle(client, replay)

    # Supply deterministic entropy at the draw boundary while exercising the
    # real experiment resolution, fixed-step model, HTTP route and renderer.
    draws = iter((next_seed, first_seed))
    monkeypatch.setattr(
        "sc_neurocore.studio.experiment_spec.secrets.randbelow", lambda _bound: next(draws)
    )
    fresh = {**inputs, "trial": "fresh"}
    for seed in (next_seed, first_seed):
        response = client.post("/api/export/svg", json=fresh)
        assert response.status_code == 200, response.text
        expected = _svg_oracle(client, {**inputs, "seed": seed})
        assert response.text == expected
        assert (response.text == first.text) is (seed == first_seed)


@pytest.mark.parametrize(
    ("inputs", "expected_mode"),
    [
        ({"name": "AdExNeuron", "seed": 71, "duration": 23.7}, "refused"),
        ({"name": "AdExNeuron", "dt": 0.1, "duration": 23.7}, "job_required"),
    ],
)
def test_svg_export_uses_model_resolution_and_admission_refusals(
    tmp_path: Path, inputs: dict[str, Any], expected_mode: str
) -> None:
    """The ordinary and SVG endpoints agree on refusals before a model runs."""
    client = _client(tmp_path, max_sync_steps=3)
    simulated = client.post("/api/models/simulate", json=inputs)
    exported = client.post("/api/export/svg", json=inputs)
    assert simulated.status_code == exported.status_code == 422
    assert exported.json() == simulated.json()
    assert exported.json()["detail"]["execution_mode"] == expected_mode


def test_progress_websocket_closes_when_policy_audit_fails(tmp_path: Path) -> None:
    """An audit outage closes the policy-gated socket with an internal code.

    The audit directory exists but its mode refuses writes, so the policy
    gateway's real audit write fails.
    """
    client = _client(tmp_path, enforce_route_policies=True)
    audit = tmp_path / "audit"
    audit.mkdir(parents=True, exist_ok=True)
    audit.chmod(0o500)
    try:
        with (
            pytest.raises(WebSocketDisconnect) as exc_info,
            client.websocket_connect("/ws/progress", headers={"origin": _ORIGIN}),
        ):
            pass
    finally:
        audit.chmod(0o700)

    assert exc_info.value.code == 1011
    assert not (audit / "studio.jsonl").exists()


def test_progress_websocket_treats_peer_disconnect_as_normal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A disconnect raised by the stream handler is consumed after acceptance."""

    async def _disconnect(websocket: WebSocket) -> None:
        del websocket
        raise WebSocketDisconnect(code=1000)

    import sc_neurocore.studio.progress as progress

    monkeypatch.setattr(progress, "ws_progress_handler", _disconnect)
    client = _client(tmp_path)

    with client.websocket_connect("/ws/progress", headers={"origin": _ORIGIN}):
        pass
