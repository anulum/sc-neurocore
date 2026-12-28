# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio export route tests

"""Exercise SVG export and progress WebSocket adapter branches."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import pytest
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
        description=(
            f"{result['model_name']}, time step {result['dt']} ms, {_seed_words(result)}, "
            f"experiment {result['run_metadata']['experiment_sha256']}"
        ),
    )


def _seed_words(result: dict[str, Any]) -> str:
    """Say which seed the model ran with, or that it draws no random number."""
    seed = result["experiment"]["randomness"]["seed"]
    return "no random input" if seed is None else f"seed {seed}"


def _seed_of(figure: str) -> int:
    """Read the seed that a figure states about itself."""
    stated = re.search(r"<desc>[^<]*, seed (\d+), experiment [0-9a-f]{64}</desc>", figure)
    assert stated is not None, figure[:400]
    return int(stated[1])


def _drawn(figure: str) -> str:
    """Return a figure without the sentence that names its experiment."""
    return re.sub(r"<desc>[^<]*</desc>\n?", "", figure, count=1)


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


@pytest.mark.parametrize(
    ("inputs", "method", "spikes"),
    [
        ({"name": "AdExNeuron", "duration": 400, "current": 500}, "identity", None),
        ({"name": "AdExNeuron", "duration": 1000, "current": 500}, "bucket-extrema", None),
        (
            {"name": "SCLapicqueLIFNeuron", "duration": 1000, "current": 100},
            "bucket-extrema",
            3333,
        ),
    ],
)
def test_svg_shows_every_raw_spike(
    tmp_path: Path, inputs: dict[str, Any], method: str, spikes: int | None
) -> None:
    """A figure marks and counts the spikes of the whole run, also those late in it."""
    client = _client(tmp_path)
    request = {**inputs, "dt": 0.1, "protocol": "constant"}
    simulated = client.post("/api/models/simulate", json=request)
    exported = client.post("/api/export/svg", json=request)
    assert simulated.status_code == exported.status_code == 200
    result = simulated.json()
    assert result["display"]["method"] == method
    times = result["raw"]["spike_times_ms"]
    assert times == [(step + 1) * result["dt"] for step in result["spikes"]]
    assert times
    assert spikes in (None, len(times))
    start, stop = result["time"][0], result["time"][-1]
    places = [60 + (time - start) * 720 / (stop - start) for time in times]
    marked = {math.floor(place): place for place in reversed(places)}
    markers = re.findall(r'<line x1="([^"]+)" [^>]*stroke="#ff5252"', exported.text)
    assert [float(marker) for marker in markers] == pytest.approx(
        [place for _, place in sorted(marked.items())], abs=0.051
    )
    joined = "" if len(markers) == len(times) else f", {len(markers)} marks"
    assert f">{len(times)} spikes{joined}</text>" in exported.text


def test_svg_export_replays_seeds_and_respects_fresh_trial(tmp_path: Path) -> None:
    """A figure states its seed, and that seed gives the same figure again."""
    client = _client(tmp_path)
    inputs = {"model_name": "PoissonNeuron", "params": {"rate_hz": 100.0}, "duration": 60.0}
    replay = {**inputs, "seed": 43, "trial": "replay"}
    first = client.post("/api/export/svg", json=replay)
    repeat = client.post("/api/export/svg", json=replay)
    assert first.status_code == repeat.status_code == 200
    assert ">integer</text>" in first.text
    assert first.text == repeat.text == _svg_oracle(client, replay)
    assert _seed_of(first.text) == 43

    seeds = set()
    for _trial in range(5):
        fresh = client.post("/api/export/svg", json={**inputs, "trial": "fresh"})
        assert fresh.status_code == 200, fresh.text
        seed = _seed_of(fresh.text)
        again = client.post("/api/export/svg", json={**inputs, "seed": seed, "trial": "replay"})
        assert (
            _drawn(again.text)
            == _drawn(fresh.text)
            == _drawn(_svg_oracle(client, {**inputs, "seed": seed}))
        )
        seeds.add(seed)
    assert len(seeds) > 1


def test_a_figure_of_a_deterministic_model_says_so(tmp_path: Path) -> None:
    """A model without random numbers has no seed to state."""
    figure = _client(tmp_path).post("/api/export/svg", json={"name": "LapicqueNeuron"}).text
    assert "<desc>LapicqueNeuron, time step 1.0 ms, no random input, experiment " in figure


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
    """Both endpoints refuse before a model runs, and only a plain run is sent to a job."""
    client = _client(tmp_path, max_sync_steps=3)
    simulated = client.post("/api/models/simulate", json=inputs)
    exported = client.post("/api/export/svg", json=inputs)
    assert simulated.status_code == exported.status_code == 422
    drawn, plain = exported.json()["detail"], simulated.json()["detail"]
    assert plain["execution_mode"] == expected_mode
    assert (drawn["execution_mode"], drawn["recommended_route"]) == ("refused", None)
    referral = ("execution_mode", "recommended_route", "async_required")
    assert all(drawn[name] == plain[name] for name in plain if name not in referral)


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


@pytest.mark.parametrize(
    ("model", "positions"),
    [
        ("SCLapicqueLIFNeuron", {"#4fc3f7": 190.0}),
        ("AdExNeuron", {"#4fc3f7": 360.0, "#81c784": 20.0}),
    ],
)
def test_svg_paints_each_isolated_state(
    tmp_path: Path, model: str, positions: dict[str, float]
) -> None:
    """One step needs a visible mark at each state, two steps already draw a segment."""
    request = {"name": model, "current": 1.0, "protocol": "constant", "dt": 0.1}
    with _client(tmp_path) as client:
        for steps in (1, 2):
            response = client.post("/api/export/svg", json={**request, "duration": steps * 0.1})
            assert response.status_code == 200, response.text
            figure = ElementTree.fromstring(response.content)
            traces = figure.findall("{http://www.w3.org/2000/svg}polyline")
            assert len(traces) == len(positions)
            assert all(len(trace.attrib["points"].split()) == steps for trace in traces)
            marks = [
                item.attrib
                for item in figure.findall("{http://www.w3.org/2000/svg}rect")
                if item.get("fill") in positions
            ]
            if steps == 2:
                assert not marks
                continue
            assert len(marks) == len(positions)
            assert {mark["fill"] for mark in marks} == positions.keys()
            for mark in marks:
                assert float(mark["width"]) == float(mark["height"]) == 4
                assert float(mark["x"]) + 2 == 60
                assert float(mark["y"]) + 2 == positions[mark["fill"]]
