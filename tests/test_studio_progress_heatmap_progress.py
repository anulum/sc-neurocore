# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio heatmap measurements through every transport

"""Check direct, streamed and job heatmaps against single catalogue model runs."""

from __future__ import annotations

import json
import socket
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from types import FrameType
from typing import Any, Literal

import pytest
import uvicorn
from starlette.testclient import TestClient
from starlette.types import ASGIApp, Message, Receive, Scope, Send
from starlette.websockets import WebSocket, WebSocketDisconnect
from websockets.exceptions import ConnectionClosedError
from websockets.sync.client import ClientConnection, connect
from websockets.typing import Origin

from sc_neurocore.neurons.models.poisson import PoissonNeuron
from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.models import simulate_model
from sc_neurocore.studio.platform import StudioRuntimeSettings
from sc_neurocore.studio.progress import _heatmap_with_progress, ws_progress_handler
from tests.studio_progress_support import run_isolated_studio_probe
from tools.host_limits import time_limit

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


def test_heatmap_worker_reports_a_missing_installed_model_source(tmp_path: Path) -> None:
    """Sanitize a real worker I/O failure and reuse the same concurrency slot."""
    outcome = run_isolated_studio_probe(
        tmp_path,
        """
import inspect
import json
import sys
import threading
from pathlib import Path

import sc_neurocore
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from sc_neurocore.neurons.models.izhikevich2007 import Izhikevich2007Neuron
from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform import StudioRuntimeSettings

source = Path(inspect.getsourcefile(Izhikevich2007Neuron))
contents = source.read_bytes()
body = json.loads(sys.argv[1])
origin = "http://127.0.0.1:8001"
app = create_app(StudioRuntimeSettings(job_root_path=str(Path.cwd() / "jobs")))
app.state.studio_progress_semaphore = threading.Semaphore(1)

def exchange(client):
    with client.websocket_connect("ws://127.0.0.1:8001/ws/progress", headers={"origin": origin}) as peer:
        peer.send_json({"op": "heatmap", "config": body})
        frames = []
        while (frame := peer.receive_json())["type"] in {"progress", "heartbeat"}:
            if frame["type"] == "progress":
                frames.append(frame["pct"])
        try:
            peer.receive_json()
        except WebSocketDisconnect as exc:
            return frames, frame, exc.code
        raise AssertionError("Expected a terminal closure")

with TestClient(app, base_url=origin) as client:
    source.unlink()
    try:
        failed = exchange(client)
    finally:
        source.write_bytes(contents)
    recovered = exchange(client)
print(json.dumps({"package": sc_neurocore.__file__, "failed": failed, "recovered": recovered}))
""",
        json.dumps({**GRID, "duration": 2.0}),
    )
    assert outcome["failed"] == [[0], {"type": "error", "msg": "Progress operation failed"}, 1000]
    progress, result, close = outcome["recovered"]
    assert progress == [index * 100 // 12 for index in range(12)]
    assert result["type"] == "complete"
    assert len(result["result"]["rates"]) == GRID["y_steps"]
    assert close == 1000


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


def test_unrepresentable_stream_clock_closes_without_job_route(client: TestClient) -> None:
    """Finish the stream with one actionable timing error before the heatmap starts."""
    with client.websocket_connect(
        "ws://127.0.0.1:8001/ws/progress", headers={"origin": "http://127.0.0.1:8001"}
    ) as socket:
        socket.send_json(
            {
                "op": "heatmap",
                "config": {**GRID, "model_name": "GatedLIFNeuron", "duration": 1e200, "dt": 1e-200},
            }
        )
        assert socket.receive_json() == {
            "type": "error",
            "code": "analysis_budget_exceeded",
            "msg": "Analysis duration or timestep is outside the supported range",
        }
        with pytest.raises(WebSocketDisconnect) as closed:
            socket.receive_json()
        assert closed.value.code == 1008


@pytest.mark.parametrize("clock", ["override", "ascending-axis", "descending-axis"])
def test_streamed_heatmap_charges_the_fastest_model_clock(tmp_path: Path, clock: str) -> None:
    """Refuse below the fastest sample cost and complete every real cell at the boundary."""
    config: dict[str, Any] = {
        "model_name": "PoissonNeuron",
        "param_y": "rate_hz",
        "y_min": 250,
        "y_max": 750,
        "y_steps": 3,
        "x_steps": 3,
        "current": -1,
        "duration": 3.0,
        "dt": None,
    }
    if clock == "override":
        clocks, seeds = (0.125, 0.125, 0.125), (71, 72, 73)
        config.update(param_x="seed", x_min=71, x_max=73, params={"dt_ms": 0.125})
    else:
        clocks = (0.125, 0.25, 0.375) if clock == "ascending-axis" else (0.375, 0.25, 0.125)
        seeds = (73, 73, 73)
        config.update(param_x="dt_ms", x_min=clocks[0], x_max=clocks[-1], seed=73)

    for ceiling in (23, 24):
        settings = StudioRuntimeSettings(
            job_root_path=str(tmp_path / str(ceiling)),
            max_sync_analysis_steps_per_simulation=ceiling,
        )
        with TestClient(
            create_app(settings), base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}
        ) as studio:
            frames, terminal = _stream(studio, config)
            direct = studio.post("/api/heatmap", json=config)
            if ceiling == 23:
                completed_job = _job(studio, config, expected_dt_ms=0.125)
        if ceiling == 23:
            assert frames == []
            assert terminal == {
                "type": "error",
                "code": "analysis_budget_exceeded",
                "msg": "Request exceeds synchronous analysis budget",
                "recommended_route": "POST /api/analysis/jobs",
            }
            assert direct.status_code == 422, direct.text
            detail = direct.json()["detail"]
            assert (detail["limit"], detail["projected"], detail["allowed"]) == (
                "steps_per_simulation",
                24,
                23,
            )
        else:
            assert frames == [index * 100 // 9 for index in range(9)]
            assert terminal["type"] == "complete", terminal
            assert direct.status_code == 200, direct.text
            assert completed_job["status"] == "completed", completed_job
            expected_result = _scientific_payload(direct.json())
            assert _scientific_payload(terminal["result"]) == expected_result
            assert _scientific_payload(completed_job["result"]) == expected_result

    for row, rate in zip(expected_result["rates"], (250, 500, 750), strict=True):
        reference = []
        for dt, seed in zip(clocks, seeds, strict=True):
            model = PoissonNeuron(rate_hz=rate, dt_ms=dt, seed=seed)
            rate_hz = sum(model.step() for _ in range(int(3.0 / dt))) * 1000.0 / 3.0
            reference.append(rate_hz)
        assert row == reference


def test_equation_heatmap_null_timestep_uses_the_playground_clock(client: TestClient) -> None:
    """Preserve the documented equation timestep when no explicit clock is supplied."""
    config = {
        "equations": ["dv/dt = -v + gain * I + bias"],
        "threshold": "v > 1",
        "reset": "v = 0",
        "param_x": "gain",
        "param_y": "bias",
        "x_min": 0.025,
        "x_max": 0.125,
        "y_min": 0.0,
        "y_max": 1.0,
        "x_steps": 3,
        "y_steps": 3,
        "duration": 2.0,
    }
    explicit = client.post("/api/heatmap", json={**config, "dt": 0.1})
    deferred = client.post("/api/heatmap", json={**config, "dt": None})
    assert deferred.status_code == explicit.status_code == 200, (explicit.text, deferred.text)
    assert deferred.json()["rates"] == explicit.json()["rates"]
    job = _job(client, {**config, "dt": None}, expected_dt_ms=0.1)
    assert job["status"] == "completed", job
    assert _scientific_payload(job["result"]) == _scientific_payload(deferred.json())


def _scientific_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Exclude the separately timestamped receipt while preserving result and manifest."""
    return {key: value for key, value in payload.items() if key != "evidence_receipt"}


def _job(
    client: TestClient, body: dict[str, Any], *, expected_dt_ms: float | None = None
) -> dict[str, Any]:
    """Collect the public process receipt after admission and terminal completion."""
    submitted = client.post("/api/analysis/jobs", json={"analysis": "heatmap", "payload": body})
    assert submitted.status_code == 200, submitted.text
    if expected_dt_ms is not None:
        assert submitted.json()["dt_ms"] == expected_dt_ms
    route = submitted.json()["status_route"]
    deadline = time.monotonic() + time_limit(40)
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
            assert release.wait(time_limit(15.0)), "No WebSocket heartbeat reached the client"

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


def test_streamed_heatmap_explicit_optional_fields_use_model_defaults(client: TestClient) -> None:
    """Treat null timestep and parameter overrides like omitted request fields."""
    body = {key: value for key, value in GRID.items() if key != "dt"}
    ordinary_progress, ordinary = _stream(client, body)
    explicit_progress, explicit = _stream(client, {**body, "dt": None, "params": None})
    assert ordinary["type"] == explicit["type"] == "complete", (ordinary, explicit)
    assert ordinary_progress == explicit_progress == [point * 100 // 12 for point in range(12)]
    assert _scientific_payload(ordinary["result"]) == _scientific_payload(explicit["result"])


@contextmanager
def _loopback_progress_server(
    tmp_path: Path,
    *,
    wrap: Callable[[ASGIApp], ASGIApp] | None = None,
    websocket_protocol: Literal["auto", "websockets"] = "auto",
) -> Iterator[tuple[str, Origin]]:
    """Run Studio in a one-slot Uvicorn server on a bound loopback socket."""
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        origin = Origin(f"http://127.0.0.1:{port}")
        app = create_app(
            StudioRuntimeSettings(
                job_root_path=str(tmp_path / "jobs"), websocket_allowed_origins=(origin,)
            )
        )
        app.state.studio_progress_semaphore = threading.Semaphore(1)
        server = uvicorn.Server(
            uvicorn.Config(
                wrap(app) if wrap is not None else app,
                log_level="warning",
                loop="asyncio",
                ws=websocket_protocol,
            )
        )
        worker = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        worker.start()
        try:
            deadline = time.monotonic() + time_limit(15.0)
            while not server.started:
                assert worker.is_alive() and time.monotonic() < deadline, "Server did not start"
                time.sleep(0.02)
            yield f"ws://127.0.0.1:{port}/ws/progress", origin
        finally:
            server.should_exit = True
            worker.join(timeout=time_limit(15.0))
            assert not worker.is_alive(), "Server did not stop"


def _connect_progress(uri: str, origin: Origin) -> ClientConnection:
    """Use the websockets default 10 second opening budget as the idle reference."""
    return connect(
        uri, origin=origin, proxy=None, open_timeout=time_limit(10.0), close_timeout=time_limit(5.0)
    )


def _complete_tcp_heatmap(uri: str, origin: Origin) -> None:
    """Require a fresh heatmap to complete on the same listener after a failed stream."""
    with _connect_progress(uri, origin) as ws:
        ws.send(json.dumps({"op": "heatmap", "config": GRID}))
        while (frame := json.loads(ws.recv(timeout=time_limit(10.0))))["type"] in {
            "progress",
            "heartbeat",
        }:
            pass
    assert frame["type"] == "complete", frame
    assert len(frame["result"]["rates"]) == GRID["y_steps"]


@pytest.mark.parametrize("outbound_type", ["websocket.send", "websocket.close"])
@pytest.mark.filterwarnings(
    "ignore:The `websockets` implementation is deprecated",
    "ignore:websockets.legacy is deprecated:DeprecationWarning",
    "ignore:remove second argument of ws_handler:DeprecationWarning",
)
def test_disconnect_during_heatmap_refusal_keeps_the_server_reusable(
    tmp_path: Path, outbound_type: str
) -> None:
    """Drop the real peer at either half of a refusal and complete a fresh sweep."""
    waiting = threading.Event()
    disconnected = threading.Event()
    finished = threading.Event()

    def observe_disconnect(app: ASGIApp) -> ASGIApp:
        """Delay exactly one outbound frame until Uvicorn receives the TCP disconnect."""

        async def middleware(scope: Scope, receive: Receive, send: Send) -> None:
            if scope["type"] != "websocket" or waiting.is_set():
                await app(scope, receive, send)
                return

            async def forward(message: Message) -> None:
                """Send through the real transport after its peer disconnects."""
                if message["type"] == outbound_type:
                    waiting.set()
                    disconnect = await receive()
                    assert disconnect["type"] == "websocket.disconnect"
                    disconnected.set()
                await send(message)

            await app(scope, receive, forward)
            finished.set()

        return middleware

    protocol: Literal["auto", "websockets"] = (
        "websockets" if outbound_type == "websocket.close" else "auto"
    )
    with _loopback_progress_server(
        tmp_path, wrap=observe_disconnect, websocket_protocol=protocol
    ) as (uri, origin):
        with _connect_progress(uri, origin) as ws:
            ws.send(
                json.dumps(
                    {
                        "op": "heatmap",
                        "config": {
                            **GRID,
                            "model_name": "GatedLIFNeuron",
                            "duration": 1e200,
                            "dt": 1e-200,
                        },
                    }
                )
            )
            if outbound_type == "websocket.close":
                error = json.loads(ws.recv(timeout=time_limit(10.0)))
                assert error["code"] == "analysis_budget_exceeded"
            assert waiting.wait(time_limit(10.0)), "The server did not reach the refusal frame"
        assert disconnected.wait(time_limit(10.0)) and finished.wait(time_limit(10.0))
        _complete_tcp_heatmap(uri, origin)


@pytest.mark.parametrize("points_started", [0, 1], ids=["before-sweep", "during-first-point"])
def test_tcp_disconnect_stops_the_real_heatmap_and_releases_its_slot(
    tmp_path: Path, points_started: int
) -> None:
    """Disconnect a real peer before the sweep or mid-sample, then run a second sweep."""
    pause_at = _heatmap_with_progress.__code__ if points_started == 0 else simulate_model.__code__
    paused = threading.Event()
    release = threading.Event()
    disconnected = threading.Event()
    finished = threading.Event()
    expired = threading.Event()
    samples = 0
    previous = threading.getprofile()

    def observe(
        frame: FrameType,
        event: Literal["call", "return", "c_call", "c_return", "c_exception"],
        arg: object,
    ) -> None:
        """Synchronize around real execution without replacing the solver or transport."""
        nonlocal samples
        if previous is not None:
            previous(frame, event, arg)
        code = frame.f_code
        if event == "call" and code is simulate_model.__code__:
            samples += 1
        if event == "call" and code is pause_at and not paused.is_set():
            paused.set()
            if not release.wait(time_limit(15.0)):
                expired.set()
        if event == "call" and code is WebSocket.close.__code__:
            disconnected.set()
        if event == "return" and code is _heatmap_with_progress.__code__:
            finished.set()

    threading.setprofile(observe)
    try:
        with _loopback_progress_server(tmp_path) as (uri, origin):
            try:
                with _connect_progress(uri, origin) as ws:
                    ws.send(json.dumps({"op": "heatmap", "config": GRID}))
                    assert paused.wait(time_limit(10.0)), (
                        "The real worker did not reach the requested sample"
                    )
                assert disconnected.wait(time_limit(10.0)), (
                    "The server did not handle the peer disconnect"
                )
                release.set()
                assert finished.wait(time_limit(10.0)) and not expired.is_set()
                assert samples == points_started
                threading.setprofile(previous)
                _complete_tcp_heatmap(uri, origin)
            finally:
                release.set()
    finally:
        threading.setprofile(previous)


def test_slow_progress_delivery_reports_an_unfinished_sweep_and_allows_retry(
    tmp_path: Path,
) -> None:
    """Exercise the real queue deadline while the live connection's sender is stalled."""
    sender_paused = threading.Event()
    worker_finished = threading.Event()
    expired = threading.Event()
    previous = threading.getprofile()

    def observe(
        frame: FrameType,
        event: Literal["call", "return", "c_call", "c_return", "c_exception"],
        arg: object,
    ) -> None:
        """Delay the server's first send while the actual solver fills its queue."""
        if previous is not None:
            previous(frame, event, arg)
        if event == "return" and frame.f_code is _heatmap_with_progress.__code__:
            worker_finished.set()
        if event == "call" and frame.f_code is WebSocket.send_json.__code__:
            message = frame.f_locals.get("data")
            if isinstance(message, dict) and message.get("step") == "heatmap":
                if not sender_paused.is_set():
                    sender_paused.set()
                    if not worker_finished.wait(time_limit(20.0)):
                        expired.set()

    threading.setprofile(observe)
    try:
        with _loopback_progress_server(tmp_path) as (uri, origin):
            with _connect_progress(uri, origin) as ws:
                config = {**GRID, "x_steps": 15, "y_steps": 15, "duration": 1.0}
                ws.send(json.dumps({"op": "heatmap", "config": config}))
                progress = []
                while True:
                    frame = json.loads(ws.recv(timeout=time_limit(25.0)))
                    if frame["type"] != "progress":
                        break
                    progress.append(frame["pct"])
                assert sender_paused.is_set() and worker_finished.is_set() and not expired.is_set()
                assert progress == [index * 100 // 225 for index in range(201)]
                assert frame == {
                    "type": "error",
                    "msg": "Progress operation ended before sending a result",
                }
                with pytest.raises(ConnectionClosedError):
                    ws.recv(timeout=time_limit(5.0))
            threading.setprofile(previous)
            _complete_tcp_heatmap(uri, origin)
    finally:
        threading.setprofile(previous)


def test_finished_worker_result_wins_when_the_queue_wait_expires(tmp_path: Path) -> None:
    """Deliver a real terminal result published between the queue deadline and worker check."""
    paused = threading.Event()
    release = threading.Event()
    terminal_ready = threading.Event()
    previous = threading.getprofile()

    def observe(
        frame: FrameType,
        event: Literal["call", "return", "c_call", "c_return", "c_exception"],
        arg: object,
    ) -> None:
        """Let the actual worker finish immediately before the handler checks its liveness."""
        if previous is not None:
            previous(frame, event, arg)
        if event != "call":
            return
        if frame.f_code is simulate_model.__code__ and not paused.is_set():
            paused.set()
            release.wait(time_limit(15.0))
        if (
            frame.f_code is threading.Thread.is_alive.__code__
            and frame.f_back is not None
            and frame.f_back.f_code is ws_progress_handler.__code__
            and paused.is_set()
            and not release.is_set()
        ):
            worker: threading.Thread = frame.f_locals["self"]
            release.set()
            worker.join(timeout=time_limit(10.0))
            if not worker.is_alive():
                terminal_ready.set()

    threading.setprofile(observe)
    try:
        with _loopback_progress_server(tmp_path) as (uri, origin):
            try:
                _complete_tcp_heatmap(uri, origin)
                assert terminal_ready.is_set(), "terminal result was not queued at the deadline"
            finally:
                release.set()
    finally:
        threading.setprofile(previous)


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
    assert frame["msg"] == detail["reason"] == "Heatmap sweep failed for 12/12 points."
    assert detail["failed_points"] == detail["total_points"] == 12
    assert detail["failure_rate"] == 1.0
    assert len(detail["failures"]) == 8
    assert detail["failures"][0] == {
        "grid_index": [0, 0],
        "param_x_value": 0.01,
        "param_y_value": -8.0,
        "reason": "params.unknown_param: unknown parameter",
    }
    assert "result" not in frame
    job = client.post("/api/analysis/jobs", json={"analysis": "heatmap", "payload": body})
    assert job.status_code == 422, job.text
    assert job.json()["detail"] == {
        "error": "invalid_analysis_payload",
        "model": GRID["model_name"],
        "field": "params.unknown_param",
        "reason": "unknown parameter",
    }
    assert client.get("/api/studio/jobs").json()["jobs"] == []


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


def test_catalogue_heatmap_replays_exact_seed_across_transports(client: TestClient) -> None:
    """A shared exact seed reproduces each independent model at its grid coordinate."""
    from sc_neurocore.neurons.models.sc_stochastic_rate_adaptation import (
        SCStochasticRateAdaptationNeuron,
    )

    seed = 2**53 + 1
    duration = 140
    body = {
        **GRID,
        "model_name": "SCStochasticRateAdaptationNeuron",
        "param_x": "f_max",
        "x_min": 180,
        "x_max": 300,
        "param_y": "delta_a",
        "y_min": 0.0,
        "y_max": 0.1,
        "y_steps": 3,
        "current": 60,
        "duration": duration,
        "dt": 1.0,
        "seed": seed,
    }
    direct = client.post("/api/heatmap", json=body)
    assert direct.status_code == 200, direct.text
    result = direct.json()
    expected = []
    for y in (0.0, 0.05, 0.1):
        row = []
        for x in (180, 240, 300):
            model = SCStochasticRateAdaptationNeuron(seed=seed, f_max=x, delta_a=y)
            row.append(sum(model.step(60.0) for _ in range(duration)) * 1000 / duration)
        expected.append(row)
    assert result["rates"] == expected
    assert result["randomness"]["seed"] == seed
    assert result["randomness"]["seed_source"] == "request"

    progress, frame = _stream(client, body)
    assert progress == [i * 100 // 9 for i in range(9)]
    assert frame["type"] == "complete", frame
    assert _scientific_payload(frame["result"]) == _scientific_payload(result)
    job = _job(client, body)
    assert job["status"] == "completed", job
    assert _scientific_payload(job["result"]) == _scientific_payload(result)


def test_fresh_equation_heatmap_replays_cells_with_its_process_seed(client: TestClient) -> None:
    """Use the worker's one draw for the whole grid, separately from a coefficient named seed."""
    inputs = {
        "equations": ["dv/dt = -v + I + scale * xi + seed"],
        "threshold": "v > 0.8",
        "reset": "v = 0",
        "dt": 0.1,
        "duration": 40.0,
        "current": 0.3,
    }
    body = {
        **inputs,
        "param_x": "scale",
        "x_min": 0.5,
        "x_max": 1.5,
        "x_steps": 3,
        "param_y": "seed",
        "y_min": 0.0,
        "y_max": 0.8,
        "y_steps": 3,
    }
    job = _job(client, {**body, "trial": "fresh"})
    assert job["status"] == "completed", job
    heatmap = job["result"]
    assert heatmap["randomness"]["seed_source"] == "drawn"
    seed = heatmap["randomness"]["seed"]
    assert 0 <= seed < 2**63
    direct = client.post("/api/heatmap", json={**body, "seed": seed, "trial": "replay"})
    assert direct.status_code == 200, direct.text
    assert direct.json()["rates"] == heatmap["rates"]

    for j, offset in enumerate(heatmap["y_values"]):
        for i, scale in enumerate(heatmap["x_values"]):
            ordinary = client.post(
                "/api/simulate",
                json={**inputs, "seed": seed, "params": {"seed": offset, "scale": scale}},
            )
            assert ordinary.status_code == 200, ordinary.text
            assert len(ordinary.json()["spikes"]) * 25 == heatmap["rates"][j][i]


def test_heatmap_reports_legacy_catalogue_seed_axis(client: TestClient) -> None:
    """Existing seed sweeps use the coordinate as each cell's seed and reject a competing seed."""
    body = {
        **GRID,
        "model_name": "PoissonNeuron",
        "param_x": "seed",
        "x_min": 71,
        "x_max": 73,
        "param_y": "rate_hz",
        "y_min": 50,
        "y_max": 250,
        "y_steps": 3,
        "current": -1,
        "duration": 100,
        "dt": 1,
    }
    direct = client.post("/api/heatmap", json=body)
    assert direct.status_code == 200, direct.text
    heatmap = direct.json()
    assert heatmap["randomness"]["seed_source"] == "sweep-axis"
    assert heatmap["randomness"]["seed"] is None
    expected = []
    for rate in (50, 150, 250):
        row = []
        for seed in (71, 72, 73):
            point = PoissonNeuron(rate_hz=rate, seed=seed)
            row.append(sum(point.step() for _ in range(100)) * 10)
        expected.append(row)
    assert heatmap["rates"] == expected

    for conflicting in ({"seed": 73}, {"trial": "fresh"}):
        refused = client.post("/api/heatmap", json={**body, **conflicting})
        assert refused.status_code == 422, refused.text
        assert refused.json()["detail"]["field"] == "seed"


def test_heatmap_refuses_randomness_without_a_model_seed_contract(client: TestClient) -> None:
    """Refuse a meaningless seed on all public transports without completing a grid."""
    body = {**GRID, "seed": 73}
    direct = client.post("/api/heatmap", json=body)
    assert direct.status_code == 422, direct.text
    detail = direct.json()["detail"]
    assert detail["field"] == "seed"
    _, frame = _stream(client, body)
    assert frame["type"] == "error"
    assert frame["detail"] == detail
    assert "result" not in frame
    refused = client.post("/api/analysis/jobs", json={"analysis": "heatmap", "payload": body})
    assert refused.status_code == 422, refused.text
    assert refused.json()["detail"] == detail
