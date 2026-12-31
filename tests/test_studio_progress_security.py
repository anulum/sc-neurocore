# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Security regression tests for Studio progress WebSocket

"""Refuse malformed requests to ``/ws/progress`` and release the slot of an operation that ends."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi import WebSocketDisconnect
from starlette.testclient import TestClient

from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform import StudioRuntimeSettings
from tests.studio_linked_installation import changed_installation, run_in_installation
from tools.host_limits import time_limit


def _make_app_and_client(
    settings: StudioRuntimeSettings | None = None,
) -> tuple[Any, TestClient]:
    """Create a real Studio FastAPI application and WebSocket test client."""
    active_settings = settings or StudioRuntimeSettings(allowed_hosts=("testserver",))
    app = create_app(runtime_settings=active_settings)
    client = TestClient(app, headers={"origin": "http://127.0.0.1:8001"})
    return app, client


@pytest.mark.parametrize(
    "import_stmt",
    [
        "import sc_neurocore.studio.progress",
        "import sc_neurocore.studio.api.export",
        "import sc_neurocore.studio.progress; import sc_neurocore.studio.api",
        "import sc_neurocore.studio.api; import sc_neurocore.studio.progress",
    ],
)
def test_progress_and_export_import_cleanly_in_fresh_interpreter(import_stmt: str) -> None:
    """Importing studio.progress directly must not fail with a circular ImportError."""
    proc = subprocess.run(
        [sys.executable, "-c", import_stmt],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"{import_stmt} failed:\n{proc.stderr}"


def test_ws_rejects_oversized_frame() -> None:
    """Oversized opening frames are refused with close code 1009 before parsing."""
    _, client = _make_app_and_client()
    oversized = json.dumps(
        {
            "op": "characterize",
            "config": {"name": "LIFNeuron", "pad": "x" * 70_000},
        }
    )
    with client.websocket_connect("/ws/progress") as ws:
        ws.send_text(oversized)
        msg = ws.receive_json()
        assert msg["type"] == "error"
        assert "maximum message size" in msg["msg"].lower()


@pytest.mark.parametrize(
    "raw_frame",
    [
        "not-json",
        "[]",
        "42",
        '{"op": 42}',
        json.dumps({"op": "characterize", "config": "not-an-object"}),
        '{"op": "characterize", "config": {"name": "AdExNeuron", "duration": NaN}}',
        '{"op": "characterize", "config": {"name": "AdExNeuron", "current": Infinity}}',
        json.dumps({"op": "characterize", "config": {"name": "AdExNeuron", "duration": True}}),
        json.dumps({"op": "characterize", "config": {"name": "AdExNeuron", "current": False}}),
        json.dumps({"op": "characterize", "config": {"name": "AdExNeuron", "dt": -0.1}}),
        json.dumps({"op": "characterize", "config": {"name": "AdExNeuron", "unknown_extra": 1}}),
        json.dumps(
            {"op": "characterize", "config": {"name": "AdExNeuron", "params": {"flag": True}}}
        ),
        json.dumps({"op": "characterize", "config": {"name": "AdExNeuron", "params": {"": 1.0}}}),
        '{"op": "heatmap", "config": {"param_x": "a", "param_y": "b", "name": "AdExNeuron", "current": 1e400}}',
        '{"op": "heatmap", "config": {"param_x": "a", "param_y": "b", "name": "AdExNeuron", "params": {"a": 1e400}}}',
        json.dumps(
            {
                "op": "characterize",
                "config": {"name": "AdExNeuron", "params": {f"p{i}": 1.0 for i in range(65)}},
            }
        ),
    ],
)
def test_ws_rejects_malformed_request_shapes(raw_frame: str) -> None:
    """Malformed JSON, non-objects, NaN/Infinity, booleans and extra keys are refused."""
    _, client = _make_app_and_client()
    with client.websocket_connect("/ws/progress") as ws:
        ws.send_text(raw_frame)
        msg = ws.receive_json()
        assert msg["type"] == "error"
        assert msg["msg"] == "Invalid request"


def test_ws_pydantic_models_reject_non_finite_current_and_params_and_accept_optional_fields() -> (
    None
):
    """Direct Pydantic validators reject non-finite floats and handle optional None/valid fields."""
    from pydantic import ValidationError
    from sc_neurocore.studio.progress import WsCharacterizeConfig, WsHeatmapConfig

    with pytest.raises(ValidationError):
        WsCharacterizeConfig(name="AdExNeuron", current=float("nan"))
    with pytest.raises(ValidationError):
        WsCharacterizeConfig(name="AdExNeuron", current=float("inf"))
    with pytest.raises(ValidationError):
        WsCharacterizeConfig(name="AdExNeuron", params={"tau": float("nan")})
    with pytest.raises(ValidationError):
        WsCharacterizeConfig(name="AdExNeuron", params={"tau": float("-inf")})

    char_none = WsCharacterizeConfig(
        name="AdExNeuron", dt=None, params=None, duration=50.0, current=5.0
    )
    assert char_none.dt is None
    assert char_none.params is None

    char_valid = WsCharacterizeConfig(
        name="AdExNeuron", dt=0.2, params={"tau_m": 20.0}, duration=50.0, current=5.0
    )
    assert char_valid.dt == 0.2
    assert char_valid.params == {"tau_m": 20.0}

    hm_none = WsHeatmapConfig(
        name="AdExNeuron",
        dt=None,
        params=None,
        param_x="a",
        x_min=0.0,
        x_max=1.0,
        x_steps=2,
        param_y="b",
        y_min=0.0,
        y_max=1.0,
        y_steps=2,
    )
    assert hm_none.dt is None
    hm_dt = WsHeatmapConfig(
        name="AdExNeuron",
        dt=0.25,
        params={"c": 1.0},
        param_x="a",
        x_min=0.0,
        x_max=1.0,
        x_steps=2,
        param_y="b",
        y_min=0.0,
        y_max=1.0,
        y_steps=2,
    )
    assert hm_dt.dt == 0.25


@pytest.mark.parametrize(
    "heatmap_config",
    [
        {"param_x": "a", "x_steps": 1000, "param_y": "b", "y_steps": 1000},
        {"param_x": "a", "x_steps": True, "param_y": "b", "y_steps": 2},
        {"param_x": "a", "x_steps": 0, "param_y": "b", "y_steps": 2},
        {"param_x": "", "x_steps": 2, "param_y": "b", "y_steps": 2},
        {"param_x": "a", "x_steps": 2, "param_y": "", "y_steps": 2},
        {"param_x": "a", "x_steps": 2, "param_y": "b", "y_steps": 2, "duration": -5.0},
        {"param_x": "a", "param_y": "b", "current": True},
        {"param_x": "a", "param_y": "b", "params": {"a": True}},
        pytest.param(
            {"param_x": "a", "param_y": "b", "current": 10**400},
            id="current-outside-float-range",
        ),
        {
            "param_x": "a",
            "x_steps": 2,
            "param_y": "b",
            "y_steps": 2,
            "params": {f"p{i}": 1.0 for i in range(65)},
        },
    ],
)
def test_ws_rejects_unbounded_or_invalid_heatmap_config(heatmap_config: dict[str, Any]) -> None:
    """Heatmap configs with excessive step counts, booleans or invalid fields are refused."""
    _, client = _make_app_and_client()
    with client, client.websocket_connect("/ws/progress") as ws:
        ws.send_json({"op": "heatmap", "config": {"name": "AdExNeuron", **heatmap_config}})
        msg = ws.receive_json()
        assert msg["type"] == "error"
        assert msg["msg"] == "Invalid request"
        with pytest.raises(WebSocketDisconnect) as disconnect:
            ws.receive_json()
        assert disconnect.value.code == 1008


def test_ws_scan_operation_starts_worker_streams_progress_and_releases_slot_on_disconnect() -> None:
    """Real /ws/progress scan route hands off to the scan worker and releases its slot on cancel."""
    generous = StudioRuntimeSettings(
        allowed_hosts=("testserver",),
        max_sync_analysis_simulations=1000,
        max_sync_analysis_total_steps=10_000_000,
    )
    app, client = _make_app_and_client(settings=generous)
    single_slot = threading.Semaphore(1)
    app.state.studio_progress_semaphore = single_slot

    with client.websocket_connect("/ws/progress") as ws:
        ws.send_json({"op": "scan"})
        while (first := ws.receive_json())["type"] == "heartbeat":
            pass
        assert first["type"] in ("progress", "complete")
        if first["type"] == "progress":
            assert first["step"] == "scan"

    deadline = time.monotonic() + time_limit(300)
    released = False
    while time.monotonic() < deadline:
        if single_slot.acquire(blocking=False):
            released = True
            single_slot.release()
            break
        time.sleep(0.05)
    assert released, "Scan concurrency slot was not released after early WebSocket disconnect"


def test_a_scan_of_an_unreadable_catalogue_tells_no_path_and_frees_its_slot(tmp_path: Path) -> None:
    """A fault that nothing foresaw ends the stream without its text, and the next scan starts."""
    fault = "def list_models():\n    raise OSError('/srv/studio/private/catalogue')\n"
    source = changed_installation(tmp_path, "studio/model_catalogue.py", fault)
    outcome = run_in_installation(
        source,
        """
import json
import threading
from pathlib import Path

from starlette.testclient import TestClient
from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform import StudioRuntimeSettings

settings = StudioRuntimeSettings(
    allowed_hosts=("testserver",), job_root_path=str(Path.cwd() / "jobs")
)
app = create_app(settings)
app.state.studio_progress_semaphore = threading.Semaphore(1)
ends = []
with TestClient(app, headers={"origin": "http://127.0.0.1:8001"}) as client:
    for _ in range(2):
        with client.websocket_connect("/ws/progress") as peer:
            peer.send_json({"op": "scan"})
            while (frame := peer.receive_json())["type"] == "heartbeat":
                pass
            ends.append(frame)
print(json.dumps({"ends": ends}))
""",
    )
    assert outcome["ends"] == [{"type": "error", "msg": "Progress operation failed"}] * 2


def test_ws_unknown_op_does_not_reflect_caller_input() -> None:
    """Unknown op errors never reflect attacker-controlled input."""
    _, client = _make_app_and_client()
    probe = "<script>alert(1)</script>"
    with client.websocket_connect("/ws/progress") as ws:
        ws.send_json({"op": probe})
        msg = ws.receive_json()
        assert msg == {"type": "error", "msg": "Unknown operation"}
        assert probe not in json.dumps(msg)


def test_ws_enforces_concurrency_cap_and_releases_slot_on_disconnect() -> None:
    """Saturated concurrency refuses extra WebSocket operations and disconnect releases slots."""
    app, client = _make_app_and_client()
    single_slot = threading.Semaphore(1)
    app.state.studio_progress_semaphore = single_slot

    assert single_slot.acquire(blocking=False)
    try:
        with client.websocket_connect("/ws/progress") as ws:
            ws.send_json({"op": "characterize", "config": {"name": "AdExNeuron", "duration": 20.0}})
            msg = ws.receive_json()
        assert msg["type"] == "error"
        assert "concurrent" in msg["msg"].lower()
    finally:
        single_slot.release()

    with client.websocket_connect("/ws/progress") as ws:
        ws.send_json({"op": "characterize", "config": {"name": "AdExNeuron", "duration": 100.0}})
        deadline = time.monotonic() + time_limit(300)
        while (first := ws.receive_json())["type"] == "heartbeat":
            assert time.monotonic() < deadline, "Waiting for operation start after heartbeat"
        assert first["type"] in ("progress", "complete")

    deadline = time.monotonic() + time_limit(300)
    released = False
    while time.monotonic() < deadline:
        if single_slot.acquire(blocking=False):
            released = True
            single_slot.release()
            break
        time.sleep(0.05)
    assert released, "Concurrency slot was not released after early WebSocket disconnect"


def test_ws_closes_idle_connection_after_receive_timeout() -> None:
    """An accepted idle connection gets a timely refusal and policy close."""
    app, client = _make_app_and_client()
    app.state.studio_progress_receive_timeout_seconds = 0.05
    with client.websocket_connect("/ws/progress") as ws:
        start = time.monotonic()
        assert ws.receive_json() == {"type": "error", "msg": "Request timed out"}
        with pytest.raises(WebSocketDisconnect) as disconnect:
            ws.receive_json()
        assert time.monotonic() - start < time_limit(10.0)
    assert disconnect.value.code == 1008


def test_ws_valid_heatmap_and_model_name_alias_succeed() -> None:
    """The model_name alias selects a real model with a measured nonsquare grid."""
    _, client = _make_app_and_client()
    with client.websocket_connect("/ws/progress") as ws:
        ws.send_json(
            {
                "op": "heatmap",
                "config": {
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
                },
            }
        )
        frames = []
        for _ in range(13):
            frame = ws.receive_json()
            frames.append(frame)
            if frame["type"] in ("complete", "error"):
                break
    assert frames[-1]["type"] == "complete", frames[-1]
    assert frames[-1]["result"]["rates"] == [
        [75.0, 125.0, 137.5],
        [75.0, 112.5, 125.0],
        [75.0, 87.5, 100.0],
        [62.5, 75.0, 87.5],
    ]
    assert [frame["pct"] for frame in frames[:-1]] == [i * 100 // 12 for i in range(12)]


def test_a_heatmap_of_one_column_needs_no_span_of_its_first_axis() -> None:
    """One value of the first parameter is swept against two of the second."""
    config = {
        "name": "Izhikevich2007Neuron",
        "param_x": "a",
        "x_min": 0.03,
        "x_max": 0.03,
        "x_steps": 1,
        "param_y": "b",
        "y_min": -8.0,
        "y_max": 4.0,
        "y_steps": 2,
        "duration": 80.0,
        "current": 500.0,
        "dt": 0.1,
    }
    _, client = _make_app_and_client()
    with client.websocket_connect("/ws/progress") as ws:
        ws.send_json({"op": "heatmap", "config": config})
        while (frame := ws.receive_json())["type"] in {"progress", "heartbeat"}:
            pass
    assert frame["type"] == "complete", frame
    assert [len(row) for row in frame["result"]["rates"]] == [1, 1]


def test_ws_non_dict_config_and_validation_errors_rejected() -> None:
    """Non-dict configs and Pydantic validation errors fail closed with 1008 on characterise and heatmap."""
    _, client = _make_app_and_client()
    for payload in [
        {"op": "characterize", "config": ["not-a-dict"]},
        {"op": "characterize", "config": {"name": ""}},
        {"op": "heatmap", "config": "not-a-dict"},
        {"op": "heatmap", "config": {"name": "AdExNeuron", "x_steps": 1, "y_steps": 1}},
    ]:
        with client.websocket_connect("/ws/progress") as ws:
            ws.send_json(payload)
            msg = ws.receive_json()
        assert msg["type"] == "error", (payload, msg)
