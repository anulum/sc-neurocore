# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Security regression tests for Studio progress WebSocket

"""Security bounds, budget guards, import isolation, cancellation and error sanitisation on ``/ws/progress``."""

from __future__ import annotations

import asyncio
import json
import queue
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from typing import Any

import pytest
from fastapi import HTTPException, WebSocketDisconnect
from starlette.testclient import TestClient

from sc_neurocore.studio.analysis import HeatmapProgress, heatmap_2d
from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.model_run_contract import ModelInputError, ModelSimulationFailure
from sc_neurocore.studio.platform import StudioRuntimeSettings
from sc_neurocore.studio.progress import (
    _characterize_with_progress,
    _heatmap_with_progress,
    _scan_with_progress,
    ws_progress_handler,
)


def _make_app_and_client(
    settings: StudioRuntimeSettings | None = None,
) -> tuple[Any, TestClient]:
    """Create a real Studio FastAPI application and WebSocket test client."""
    active_settings = settings or StudioRuntimeSettings(allowed_hosts=("testserver",))
    app = create_app(runtime_settings=active_settings)
    client = TestClient(app, headers={"origin": "http://127.0.0.1:8001"})
    return app, client


def _sample_trace(rate_hz: float = 0.0) -> dict[str, Any]:
    """Build a minimal deterministic simulation trace payload for worker unit tests."""
    return {
        "time": [0.0, 0.1],
        "states": {"v": [-65.0, -64.0]},
        "spikes": [0.1] if rate_hz > 0 else [],
        "spike_count": 1 if rate_hz > 0 else 0,
        "stats": {"rate_hz": rate_hz},
        "dt": 0.1,
        "n_steps": 2,
    }


def _worker_heatmap(
    simulate: Callable[..., dict[str, Any]], progress: HeatmapProgress
) -> dict[str, Any]:
    """Exercise the real sweep while injecting simulator and transport faults."""
    return heatmap_2d(
        simulate, {"params": {}}, "a", 1.0, 2.0, 2, "b", 1.0, 2.0, 2, progress=progress
    )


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
        '{"op": "characterize", "config": {"duration": NaN}}',
        '{"op": "characterize", "config": {"current": Infinity}}',
        json.dumps({"op": "characterize", "config": {"duration": True}}),
        json.dumps({"op": "characterize", "config": {"current": False}}),
        json.dumps({"op": "characterize", "config": {"dt": -0.1}}),
        json.dumps({"op": "characterize", "config": {"unknown_extra": 1}}),
        json.dumps({"op": "characterize", "config": {"params": {"flag": True}}}),
        json.dumps({"op": "characterize", "config": {"params": {"": 1.0}}}),
        '{"op": "heatmap", "config": {"param_x": "a", "param_y": "b", "current": 1e400}}',
        '{"op": "heatmap", "config": {"param_x": "a", "param_y": "b", "params": {"a": 1e400}}}',
        json.dumps(
            {
                "op": "characterize",
                "config": {"params": {f"p{i}": 1.0 for i in range(65)}},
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
        WsCharacterizeConfig(current=float("nan"))
    with pytest.raises(ValidationError):
        WsCharacterizeConfig(current=float("inf"))
    with pytest.raises(ValidationError):
        WsCharacterizeConfig(params={"tau": float("nan")})
    with pytest.raises(ValidationError):
        WsCharacterizeConfig(params={"tau": float("-inf")})

    char_none = WsCharacterizeConfig(dt=None, params=None, duration=50.0, current=5.0)
    assert char_none.dt is None
    assert char_none.params is None

    char_valid = WsCharacterizeConfig(dt=0.2, params={"tau_m": 20.0}, duration=50.0, current=5.0)
    assert char_valid.dt == 0.2
    assert char_valid.params == {"tau_m": 20.0}

    hm_none = WsHeatmapConfig(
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
        ws.send_json({"op": "heatmap", "config": heatmap_config})
        msg = ws.receive_json()
        assert msg["type"] == "error"
        assert msg["msg"] == "Invalid request"
        with pytest.raises(WebSocketDisconnect) as disconnect:
            ws.receive_json()
        assert disconnect.value.code == 1008


def test_ws_enforces_analysis_budget_on_all_operations() -> None:
    """Configured synchronous analysis ceilings reject over-budget WebSocket operations."""
    tight_settings = StudioRuntimeSettings(
        allowed_hosts=("testserver",),
        max_sync_analysis_simulations=5,
        max_sync_analysis_steps_per_simulation=50,
        max_sync_analysis_total_steps=100,
    )
    _, client = _make_app_and_client(tight_settings)

    payloads: list[dict[str, Any]] = [
        {"op": "characterize", "config": {"name": "LIFNeuron", "duration": 200.0}},
        {
            "op": "heatmap",
            "config": {
                "name": "LIFNeuron",
                "param_x": "tau_m",
                "param_y": "v_thresh",
                "x_steps": 4,
                "y_steps": 4,
                "duration": 50.0,
            },
        },
        {"op": "scan"},
    ]
    for payload in payloads:
        with client.websocket_connect("/ws/progress") as ws:
            ws.send_json(payload)
            while (msg := ws.receive_json())["type"] == "heartbeat":
                pass
        assert msg["type"] == "error"
        assert msg.get("code") == "analysis_budget_exceeded"
        assert isinstance(msg.get("recommended_route"), str)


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

    deadline = time.monotonic() + 5.0
    released = False
    while time.monotonic() < deadline:
        if single_slot.acquire(blocking=False):
            released = True
            single_slot.release()
            break
        time.sleep(0.05)
    assert released, "Scan concurrency slot was not released after early WebSocket disconnect"


def test_ws_unknown_op_does_not_reflect_caller_input() -> None:
    """Unknown op errors never reflect attacker-controlled input."""
    _, client = _make_app_and_client()
    probe = "<script>alert(1)</script>"
    with client.websocket_connect("/ws/progress") as ws:
        ws.send_json({"op": probe})
        msg = ws.receive_json()
        assert msg == {"type": "error", "msg": "Unknown operation"}
        assert probe not in json.dumps(msg)


def test_workers_sanitise_internal_exceptions() -> None:
    """Internal worker exceptions and secret paths are never leaked to WebSocket clients."""
    from sc_neurocore.studio.progress import _public_progress_error

    secret = "/etc/shadow leaked traceback token"

    def failing_sim(**kw: Any) -> dict[str, Any]:
        raise RuntimeError(secret)

    q_char: queue.Queue[dict[str, Any]] = queue.Queue()
    _characterize_with_progress(failing_sim, {"current": 10.0}, q_char)
    msgs_char = []
    while not q_char.empty():
        msgs_char.append(q_char.get_nowait())
    assert msgs_char[-1]["type"] == "error"
    assert secret not in msgs_char[-1]["msg"]
    assert msgs_char[-1]["msg"] == "Progress operation failed"

    q_hm: queue.Queue[dict[str, Any]] = queue.Queue()
    _heatmap_with_progress(lambda progress: _worker_heatmap(failing_sim, progress), q_hm)
    msgs_hm = []
    while not q_hm.empty():
        msgs_hm.append(q_hm.get_nowait())
    assert msgs_hm[-1] == {"type": "error", "msg": "Progress operation failed"}

    def failing_list_models() -> list[dict[str, Any]]:
        raise RuntimeError(secret)

    q_scan: queue.Queue[dict[str, Any]] = queue.Queue()
    _scan_with_progress(q_scan, list_models_fn=failing_list_models)
    msgs_scan = []
    while not q_scan.empty():
        msgs_scan.append(q_scan.get_nowait())
    assert msgs_scan[-1] == {"type": "error", "msg": "Progress operation failed"}

    assert (
        _public_progress_error(ModelInputError(model="LIFNeuron", field="dt", reason="bad dt"))
        == "Invalid simulation input"
    )
    assert (
        _public_progress_error(
            ModelSimulationFailure(
                model="LIFNeuron",
                backend="python",
                step=1,
                time_ms=0.1,
                diagnostic="overflow",
            )
        )
        == "Simulation failed"
    )


def test_workers_cover_cancellation_backpressure_and_edge_branches() -> None:
    """All three workers honour pre-cancel, mid-run cancel, full-queue timeout and fault branches."""
    from sc_neurocore.studio.progress import _emit_progress

    full_q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=1)
    full_q.put({"type": "sentinel"})
    cancel = threading.Event()
    cancel.set()

    # _emit_progress when cancel_event is already set
    assert _emit_progress(full_q, {"type": "progress"}, cancel) is False

    # Pre-cancelled workers do zero work
    calls = 0

    def counting_sim(**kw: Any) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return _sample_trace()

    _characterize_with_progress(counting_sim, {"current": 10.0}, full_q, cancel_event=cancel)
    _heatmap_with_progress(
        lambda progress: _worker_heatmap(counting_sim, progress), full_q, cancel_event=cancel
    )
    _scan_with_progress(full_q, cancel_event=cancel)
    assert calls == 0

    # Bounded timeout when queue stays full without cancel_event set
    uncancelled = threading.Event()
    assert (
        _emit_progress(full_q, {"type": "progress"}, uncancelled, put_timeout=0.01, max_wait=0.02)
        is False
    )

    # _characterize_with_progress: full queue on initial progress emit
    _characterize_with_progress(
        counting_sim, {"current": 10.0}, full_q, put_timeout=0.005, max_wait=0.01
    )
    assert calls == 0

    # _characterize_with_progress: cancel during FI curve loop
    fi_cancel = threading.Event()

    def cancel_after_base(**kw: Any) -> dict[str, Any]:
        fi_cancel.set()
        return _sample_trace()

    _characterize_with_progress(
        cancel_after_base, {"current": 10.0}, queue.Queue(), cancel_event=fi_cancel
    )

    # _characterize_with_progress: full queue during FI curve emit
    q_fi_full: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=1)
    _characterize_with_progress(
        lambda **kw: _sample_trace(),
        {"current": 10.0},
        q_fi_full,
        put_timeout=0.005,
        max_wait=0.01,
    )
    assert q_fi_full.qsize() == 1

    # An unexpected failure during the sweep must terminate without a scientific result.
    step_counter = 0

    def mixed_char_sim(**kw: Any) -> dict[str, Any]:
        nonlocal step_counter
        step_counter += 1
        if step_counter == 2:
            raise RuntimeError("transient FI step fault")
        return _sample_trace(rate_hz=0.0)

    q_mixed: queue.Queue[dict[str, Any]] = queue.Queue()
    _characterize_with_progress(
        mixed_char_sim,
        {"current": 10.0, "params": {"zero_p": 0.0, "bad_p": 1.0}},
        q_mixed,
    )
    mixed_msgs = []
    while not q_mixed.empty():
        mixed_msgs.append(q_mixed.get_nowait())
    assert mixed_msgs[-1] == {"type": "error", "msg": "Progress operation failed"}
    assert step_counter == 2

    # _characterize_with_progress: cancel right before sensitivity loop (1 base + 12 FI = 13 calls)
    sens_cancel = threading.Event()
    fi_count = 0

    def cancel_before_sens(**kw: Any) -> dict[str, Any]:
        nonlocal fi_count
        fi_count += 1
        if fi_count >= 13:
            sens_cancel.set()
        return _sample_trace()

    _characterize_with_progress(
        cancel_before_sens,
        {"current": 10.0, "params": {"tau": 10.0}},
        queue.Queue(),
        cancel_event=sens_cancel,
    )

    # _characterize_with_progress: full queue right on sensitivity emit (1 base + 12 FI = 13 emits fit)
    q_sens_full: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=13)
    _characterize_with_progress(
        lambda **kw: _sample_trace(),
        {"current": 10.0, "params": {"tau": 10.0}},
        q_sens_full,
        put_timeout=0.005,
        max_wait=0.01,
    )
    assert q_sens_full.qsize() == 13

    # _heatmap_with_progress: mid-loop cancel & full-queue backpressure
    hm_cancel = threading.Event()

    def cancel_on_first_cell(**kw: Any) -> dict[str, Any]:
        hm_cancel.set()
        return _sample_trace(rate_hz=5.0)

    _heatmap_with_progress(
        lambda progress: _worker_heatmap(cancel_on_first_cell, progress),
        queue.Queue(),
        cancel_event=hm_cancel,
    )
    _heatmap_with_progress(
        lambda progress: _worker_heatmap(counting_sim, progress),
        full_q,
        put_timeout=0.005,
        max_wait=0.01,
    )

    # _scan_with_progress: mid-loop cancel, full-queue backpressure, success & per-model error
    two_models = [
        {"name": "M1", "category": "test"},
        {"name": "M2", "category": "test"},
    ]
    scan_cancel = threading.Event()

    def cancel_on_first_model(**kw: Any) -> dict[str, Any]:
        scan_cancel.set()
        return _sample_trace(rate_hz=12.0)

    _scan_with_progress(
        queue.Queue(),
        cancel_event=scan_cancel,
        list_models_fn=lambda: two_models,
        simulate_model_fn=cancel_on_first_model,
    )
    _scan_with_progress(
        full_q,
        put_timeout=0.005,
        max_wait=0.01,
        list_models_fn=lambda: two_models,
        simulate_model_fn=lambda **kw: _sample_trace(),
    )
    q_scan_mix: queue.Queue[dict[str, Any]] = queue.Queue()

    def flaky_scan_sim(*, name: str, **kw: Any) -> dict[str, Any]:
        if name == "M2":
            raise RuntimeError("model M2 fault")
        return _sample_trace(rate_hz=8.0)

    _scan_with_progress(
        q_scan_mix,
        list_models_fn=lambda: two_models,
        simulate_model_fn=flaky_scan_sim,
    )
    scan_msgs = []
    while not q_scan_mix.empty():
        scan_msgs.append(q_scan_mix.get_nowait())
    assert scan_msgs[-1]["type"] == "complete"
    assert scan_msgs[-1]["result"][1]["pattern"] == "error"


def test_ws_disconnect_races_budget_payload_receive_fault_and_thread_start_failure() -> None:
    """Cover _send_error_and_close disconnect races, budget payload, receive fault and thread failure."""
    from sc_neurocore.studio.progress import _budget_error_payload, _send_error_and_close

    # _budget_error_payload without recommended_route
    no_route = _budget_error_payload(
        HTTPException(status_code=422, detail={"code": "analysis_budget_exceeded"})
    )
    assert "recommended_route" not in no_route

    # _send_error_and_close when send_json fails or close fails
    class _SendFailSocket:
        async def send_json(self, payload: dict[str, Any]) -> None:
            raise RuntimeError("already closed")

        async def close(self, code: int = 1000) -> None:
            raise AssertionError("close must not be called when send_json raises")

    class _CloseFailSocket:
        def __init__(self) -> None:
            self.sent: list[dict[str, Any]] = []

        async def send_json(self, payload: dict[str, Any]) -> None:
            self.sent.append(payload)

        async def close(self, code: int = 1000) -> None:
            raise WebSocketDisconnect(code=1001)

    asyncio.run(_send_error_and_close(_SendFailSocket(), {"type": "error"}))
    close_fail_ws = _CloseFailSocket()
    asyncio.run(_send_error_and_close(close_fail_ws, {"type": "error"}, code=1008))
    assert close_fail_ws.sent == [{"type": "error"}]

    # Unexpected exception in receive_text -> 1008 Invalid request
    class _ReceiveErrorSocket:
        def __init__(self) -> None:
            self.sent: list[dict[str, Any]] = []
            self.closed_code: int | None = None

        async def receive_text(self) -> str:
            raise ValueError("corrupted websocket frame")

        async def send_json(self, payload: dict[str, Any]) -> None:
            self.sent.append(payload)

        async def close(self, code: int = 1000) -> None:
            self.closed_code = code

    recv_err_ws = _ReceiveErrorSocket()
    asyncio.run(ws_progress_handler(recv_err_ws))
    assert recv_err_ws.sent == [{"type": "error", "msg": "Invalid request"}]
    assert recv_err_ws.closed_code == 1008

    # WebSocketDisconnect in receive_text -> clean early return
    class _ReceiveDisconnectSocket:
        async def receive_text(self) -> str:
            raise WebSocketDisconnect(code=1001)

    asyncio.run(ws_progress_handler(_ReceiveDisconnectSocket()))

    # Thread start failure releases semaphore slot and returns code 1011
    class _FailingThread:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

        def start(self) -> None:
            raise RuntimeError("cannot start thread")

    class _ValidCharSocket:
        def __init__(self) -> None:
            self.sent: list[dict[str, Any]] = []
            self.closed_code: int | None = None

        async def receive_text(self) -> str:
            return json.dumps(
                {"op": "characterize", "config": {"name": "LIFNeuron", "duration": 20.0}}
            )

        async def send_json(self, payload: dict[str, Any]) -> None:
            self.sent.append(payload)

        async def close(self, code: int = 1000) -> None:
            self.closed_code = code

    slot = threading.Semaphore(1)
    fail_thread_ws = _ValidCharSocket()
    asyncio.run(
        ws_progress_handler(
            fail_thread_ws,
            concurrency_semaphore=slot,
            thread_factory=_FailingThread,
        )
    )
    assert fail_thread_ws.sent == [{"type": "error", "msg": "Progress operation failed"}]
    assert fail_thread_ws.closed_code == 1011
    assert slot.acquire(blocking=False), "Semaphore slot leaked after thread.start() failure"
    slot.release()


def test_ws_enforces_concurrency_cap_and_releases_slot_on_disconnect() -> None:
    """Saturated concurrency refuses extra WebSocket operations and disconnect releases slots."""
    app, client = _make_app_and_client()
    single_slot = threading.Semaphore(1)
    app.state.studio_progress_semaphore = single_slot

    assert single_slot.acquire(blocking=False)
    try:
        with client.websocket_connect("/ws/progress") as ws:
            ws.send_json({"op": "characterize", "config": {"name": "LIFNeuron", "duration": 20.0}})
            msg = ws.receive_json()
        assert msg["type"] == "error"
        assert "concurrent" in msg["msg"].lower()
    finally:
        single_slot.release()

    with client.websocket_connect("/ws/progress") as ws:
        ws.send_json({"op": "characterize", "config": {"name": "AdExNeuron", "duration": 100.0}})
        deadline = time.monotonic() + 15.0
        while (first := ws.receive_json())["type"] == "heartbeat":
            assert time.monotonic() < deadline, "Waiting for operation start after heartbeat"
        assert first["type"] in ("progress", "complete")

    deadline = time.monotonic() + 5.0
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
        assert time.monotonic() - start < 1.0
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


def test_ws_characterize_sensitivity_cancel_and_backpressure_branches() -> None:
    """Characterise sensitivity loop exits cleanly on cancellation and full-queue backpressure."""
    calls = 0

    def counting_sim(**kw: Any) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return _sample_trace(rate_hz=10.0)

    # Cancel right as sensitivity loop starts (after 1 baseline + 20 FI calls = 21 calls)
    ev = threading.Event()

    def cancel_at_sens(**kw: Any) -> dict[str, Any]:
        res = counting_sim(**kw)
        if calls >= 21:
            ev.set()
        return res

    q1: queue.Queue[dict[str, Any]] = queue.Queue()
    _characterize_with_progress(
        cancel_at_sens,
        {"params": {"g_l": 0.1, "zero_p": 0.0}},
        q1,
        cancel_event=ev,
    )
    assert calls == 21

    # Backpressure in sensitivity loop: fill tiny queue so _emit_progress times out cleanly
    q_tiny: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=21)
    calls = 0
    _characterize_with_progress(
        counting_sim,
        {"params": {"g_l": 0.1, "v_th": -50.0}},
        q_tiny,
        put_timeout=0.005,
        max_wait=0.015,
    )
    assert q_tiny.full()


def test_ws_non_dict_config_and_validation_errors_rejected() -> None:
    """Non-dict configs and Pydantic validation errors fail closed with 1008 on characterise and heatmap."""
    _, client = _make_app_and_client()
    for payload in [
        {"op": "characterize", "config": ["not-a-dict"]},
        {"op": "characterize", "config": {"name": ""}},
        {"op": "heatmap", "config": "not-a-dict"},
        {"op": "heatmap", "config": {"x_steps": 1, "y_steps": 1}},
    ]:
        with client.websocket_connect("/ws/progress") as ws:
            ws.send_json(payload)
            msg = ws.receive_json()
        assert msg["type"] == "error", (payload, msg)


def test_ws_heartbeat_and_peer_disconnect_during_stream() -> None:
    """Long-running worker emits heartbeat frames and cleans up cleanly on peer disconnect."""
    import asyncio
    from fastapi import WebSocketDisconnect
    from sc_neurocore.studio.progress import ws_progress_handler

    class SlowDisconnectWS:
        def __init__(self, *, disconnect_on_send: bool) -> None:
            self.sent: list[dict[str, Any]] = []
            self.closed = False
            self.disconnect_on_send = disconnect_on_send
            self.app = None

        async def receive_text(self) -> str:
            return json.dumps({"op": "scan"})

        async def send_json(self, data: dict[str, Any]) -> None:
            self.sent.append(data)
            if self.disconnect_on_send:
                raise WebSocketDisconnect(code=1001)

        async def close(self, code: int = 1000) -> None:
            self.closed = True
            if self.disconnect_on_send:
                raise WebSocketDisconnect(code=1001)

    class SlowThread:
        def __init__(
            self,
            *,
            target: Any,
            args: tuple[Any, ...] = (),
            daemon: bool = True,
        ) -> None:
            self._alive = True
            self._sem = args[1] if len(args) > 1 else None
            self._t = threading.Thread(target=self._run, daemon=daemon)

        def _run(self) -> None:
            try:
                time.sleep(1.15)
            finally:
                if self._sem is not None:
                    self._sem.release()
                self._alive = False

        def start(self) -> None:
            self._t.start()

        def is_alive(self) -> bool:
            return self._alive

    ws_hb = SlowDisconnectWS(disconnect_on_send=False)
    asyncio.run(ws_progress_handler(ws_hb, thread_factory=SlowThread))
    assert any(m.get("type") == "heartbeat" for m in ws_hb.sent)
    assert ws_hb.closed

    ws_disc = SlowDisconnectWS(disconnect_on_send=True)
    asyncio.run(ws_progress_handler(ws_disc, thread_factory=SlowThread))
    assert ws_disc.closed
