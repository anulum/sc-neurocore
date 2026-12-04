# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio heatmap measurements through every transport

"""Check direct, streamed and job heatmaps against single catalogue model runs."""

from __future__ import annotations

import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from types import FrameType
from typing import Any, Literal

import pytest
from starlette.testclient import TestClient

from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.models import simulate_model
from sc_neurocore.studio.platform import StudioRuntimeSettings

GRID = {
    "model_name": "Izhikevich2007Neuron",
    "param_x": "a",
    "x_min": 0.01,
    "x_max": 0.08,
    "x_steps": 3,
    "param_y": "b",
    "y_min": -8.0,
    "y_max": 4.0,
    "y_steps": 4,
    "duration": 80.0,
    "current": 500.0,
    "dt": 0.1,
}


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    """Run the real Studio server with isolated process-job custody."""
    with TestClient(
        create_app(StudioRuntimeSettings(job_root_path=str(tmp_path / "jobs"))),
        base_url="http://127.0.0.1",
        headers={"sec-fetch-site": "none"},
    ) as app:
        yield app


def _stream(
    client: TestClient,
    body: dict[str, Any],
    *,
    on_heartbeat: Callable[[int], None] | None = None,
) -> tuple[list[int], dict[str, Any]]:
    """Read progress and the single terminal frame from the real WebSocket."""
    frames: list[int] = []
    with client.websocket_connect(
        "ws://127.0.0.1:8001/ws/progress", headers={"origin": "http://127.0.0.1:8001"}
    ) as socket:
        socket.send_json({"op": "heatmap", "config": body})
        while True:
            message = socket.receive_json()
            kind = message["type"]
            if kind == "heartbeat":
                if on_heartbeat is not None:
                    on_heartbeat(len(frames))
            elif kind == "progress":
                frames.append(message["pct"])
            else:
                assert kind in ("complete", "error"), message
                return frames, dict(message)


def _scientific_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Exclude the separately timestamped receipt while preserving result and manifest."""
    return {key: value for key, value in payload.items() if key != "evidence_receipt"}


def _job(client: TestClient, body: dict[str, Any]) -> dict[str, Any]:
    """Collect the public process receipt after admission and terminal completion."""
    submitted = client.post("/api/analysis/jobs", json={"analysis": "heatmap", "payload": body})
    assert submitted.status_code == 200, submitted.text
    route = submitted.json()["status_route"]
    deadline = time.monotonic() + 40
    while time.monotonic() < deadline:
        response = client.get(route)
        assert response.status_code == 200, response.text
        result: dict[str, Any] = response.json()
        if result["status"] in ("completed", "failed", "timed_out", "cancelled"):
            assert result["execution_model"] == "process"
            return result
        time.sleep(0.05)
    pytest.fail("The admitted heatmap process did not reach a terminal state")


def test_heatmap_progress_continues_after_a_heartbeat(client: TestClient) -> None:
    """Require all real cell updates and the result after a quiet interval."""
    http = client.post("/api/heatmap", json=GRID)
    assert http.status_code == 200, http.text
    expected = _scientific_payload(http.json())
    paused_cell = 8
    waiting = threading.Event()
    release = threading.Event()
    heartbeats: list[int] = []
    sampled = 0
    previous = threading.getprofile()

    def observe_cell(
        frame: FrameType,
        event: Literal["call", "return", "c_call", "c_return", "c_exception"],
        arg: object,
    ) -> None:
        """Pause the real worker before it runs the eighth cell."""
        nonlocal sampled
        if previous is not None:
            previous(frame, event, arg)
        if event != "call" or frame.f_code is not simulate_model.__code__:
            return
        sampled += 1
        if sampled == paused_cell:
            sys.setprofile(previous)
            waiting.set()
            assert release.wait(15.0), "No WebSocket heartbeat reached the client"

    def receive_heartbeat(progress_count: int) -> None:
        """Resume the worker when the server reports that it is still running."""
        if progress_count == paused_cell and waiting.is_set() and not release.is_set():
            heartbeats.append(progress_count)
            release.set()

    threading.setprofile(observe_cell)
    try:
        progress, frame = _stream(client, GRID, on_heartbeat=receive_heartbeat)
    finally:
        threading.setprofile(previous)
        release.set()

    assert (frame["type"], progress, heartbeats) == (
        "complete",
        [i * 100 // 12 for i in range(12)],
        [paused_cell],
    )
    assert _scientific_payload(frame["result"]) == expected


@pytest.mark.parametrize(
    ("protocol", "current"), [("constant", 500.0), ("sine", 500.0), ("constant", 0.0)]
)
def test_heatmap_progress(client: TestClient, protocol: str, current: float) -> None:
    """Verify each rectangular cell, explicit drive, and all transport manifests."""
    body = {**GRID, "protocol": protocol, "current": current, "frequency_hz": 10.0}
    http = client.post("/api/heatmap", json=body)
    assert http.status_code == 200, http.text
    result = http.json()
    alias = dict(body)
    alias["name"] = alias.pop("model_name")
    progress, frame = _stream(client, alias)
    assert progress == [i * 100 // 12 for i in range(12)]
    assert frame["type"] == "complete", frame
    assert _scientific_payload(frame["result"]) == _scientific_payload(result)
    job = _job(client, body)
    assert job["status"] == "completed", job
    assert _scientific_payload(job["result"]) == _scientific_payload(result)

    expected: list[list[float]] = []
    for y_value in result["y_values"]:
        row = []
        for x_value in result["x_values"]:
            ordinary = client.post(
                "/api/models/simulate",
                json={
                    "name": body["model_name"],
                    "dt": body["dt"],
                    "duration": body["duration"],
                    "current": current,
                    "protocol": protocol,
                    "frequency_hz": 10.0,
                    "params": {"a": x_value, "b": y_value},
                },
            )
            assert ordinary.status_code == 200, ordinary.text
            trace = ordinary.json()
            row.append(trace["spike_count"] * 1000 / body["duration"])
        expected.append(row)
    assert result["x_values"] == [0.01, 0.045000000000000005, 0.08]
    assert result["y_values"] == [-8.0, -4.0, 0.0, 4.0]
    assert result["rates"] == expected
    assert result["current"] == current
    assert result["protocol"] == protocol
    assert result["rate_max"] == max(map(max, expected))
    assert result["rate_min"] == min(map(min, expected))
    assert result["analysis_metadata"]["domain"] == "complete"
    if current == 0.0:
        assert result["rates"] == [[0.0] * 3] * 4
    else:
        assert len({rate for row in expected for rate in row}) > 2
    if protocol == "sine":
        assert result["frequency_hz"] == 10.0
        assert result["rates"][0] != [75.0, 125.0, 137.5]


def test_bad_parameter_cannot_complete_as_silence(client: TestClient) -> None:
    """Report a bounded sample of refused coordinates and publish no job result."""
    body = {**GRID, "param_x": "unknown_param"}
    http = client.post("/api/heatmap", json=body)
    assert http.status_code == 422, http.text
    detail = http.json()["detail"]
    _, frame = _stream(client, body)
    assert frame["type"] == "error"
    assert frame["detail"] == detail
    assert detail["failed_points"] == detail["total_points"] == 12
    assert detail["failure_rate"] == 1.0
    assert len(detail["failures"]) == 8
    assert detail["failures"][0] == {
        "grid_index": [0, 0],
        "param_x_value": 0.01,
        "param_y_value": -8.0,
        "reason": "Invalid simulation input",
    }
    assert "result" not in frame
    job = _job(client, body)
    assert job["status"] == "failed", job
    assert job["error"] == (
        "The heatmap could not measure every requested point. Check both sweep parameters and ranges."
    )
    assert job["result"] is None
    assert job["artifacts"] == []


@pytest.mark.parametrize(
    "changes",
    [{"param_y": "a"}, {"x_min": -1e308, "x_max": 1e308}],
)
def test_ambiguous_or_nonfinite_grids_are_refused_before_sampling(
    client: TestClient, changes: dict[str, Any]
) -> None:
    """Return the same actionable grid refusal without scheduling individual points."""
    body = {**GRID, **changes}
    http = client.post("/api/heatmap", json=body)
    assert http.status_code == 422, http.text
    progress, frame = _stream(client, body)
    assert progress == []
    assert frame["type"] == "error"
    assert frame["detail"] == http.json()["detail"]
