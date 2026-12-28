# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Studio progress scan progress

"""Focused suite: TestScanProgress from former test_studio_progress.py."""

from __future__ import annotations

import json
import threading
import time
from contextlib import closing
from http.client import HTTPConnection
from pathlib import Path
from types import FrameType
from typing import Literal
from urllib.parse import urlsplit

import pytest
from starlette.testclient import TestClient
from starlette.websockets import WebSocket
from websockets.sync.client import connect

from sc_neurocore.studio.api.analysis_guards import _guard_model_scan_request
from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.models import list_models, simulate_model
from sc_neurocore.studio.platform import StudioRuntimeSettings
from sc_neurocore.studio.progress import _emit_progress, _run_with_semaphore, _scan_with_progress
from tests.studio_progress_support import run_isolated_studio_probe
from tests.test_studio_progress_heatmap_progress import (
    _complete_tcp_heatmap,
    _loopback_progress_server,
)
from tools.host_limits import time_limit


def test_scan_reports_a_corrupt_installed_descriptor_as_one_failed_model(tmp_path: Path) -> None:
    """A corrupt installed descriptor fails its own model's row, never the whole scan.

    The catalogue lists a model whose descriptor cannot be read as invalid,
    never dropped, so a cold catalogue read survives the damage. The scan of a
    real installation runs once healthy and once with one descriptor cut off:
    the second differs only in that model failing, and no frame carries the
    parser's text.
    """
    outcome = run_isolated_studio_probe(
        tmp_path,
        """
import json
import threading
from pathlib import Path

import sc_neurocore
from starlette.testclient import TestClient
from sc_neurocore.neurons.model_catalogue import descriptor_path
from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform import StudioRuntimeSettings

origin = "http://127.0.0.1:8001"
app = create_app(StudioRuntimeSettings(job_root_path=str(Path.cwd() / "jobs")))
app.state.studio_progress_semaphore = threading.Semaphore(1)


def scan(client):
    frames = []
    with client.websocket_connect("ws://127.0.0.1:8001/ws/progress", headers={"origin": origin}) as peer:
        peer.send_json({"op": "scan"})
        while (frame := peer.receive_json())["type"] not in ("complete", "error"):
            frames.append(frame)
    frames.append(frame)
    return frames


with TestClient(app, base_url=origin) as client:
    healthy = scan(client)
    descriptor_path("Izhikevich2007Neuron").write_text("[metadata", encoding="utf-8")
    damaged = scan(client)


def failing(frames):
    return sorted(row["name"] for row in frames[-1]["result"] if row["pattern"] == "error")


print(json.dumps({
    "package": sc_neurocore.__file__,
    "types": [healthy[-1]["type"], damaged[-1]["type"]],
    "rows": [len(healthy[-1]["result"]), len(damaged[-1]["result"])],
    "newly_failing": sorted(set(failing(damaged)) - set(failing(healthy))),
    "recovered": sorted(set(failing(healthy)) - set(failing(damaged))),
    "victim": next(row for row in damaged[-1]["result"] if row["name"] == "Izhikevich2007Neuron"),
    "parser_text": any("[metadata" in json.dumps(frame) or "TOMLDecodeError" in json.dumps(frame) for frame in damaged),
}))
""",
    )
    assert outcome["types"] == ["complete", "complete"]
    assert outcome["rows"][0] == outcome["rows"][1] > 100
    assert outcome["newly_failing"] == ["Izhikevich2007Neuron"]
    assert outcome["recovered"] == []
    assert outcome["victim"]["pattern"] == "error"
    assert outcome["victim"]["description"] == "Simulation failed"
    assert outcome["parser_text"] is False


class TestScanProgress:
    """Progress messages of a streamed model scan."""

    def test_scan_produces_results(self) -> None:
        """Stream the real catalogue in order and verify a reported rate against simulation."""
        settings = StudioRuntimeSettings(
            allowed_hosts=("testserver",),
            max_sync_analysis_simulations=1000,
            max_sync_analysis_total_steps=10_000_000,
        )
        with TestClient(
            create_app(settings), headers={"origin": "http://127.0.0.1:8001"}
        ) as client:
            catalogue = client.get("/api/models")
            assert catalogue.status_code == 200, catalogue.text
            names = [entry["name"] for entry in catalogue.json()]
            assert "AdExNeuron" in names
            progress = []
            deadline = time.monotonic() + time_limit(120.0)
            with client.websocket_connect("/ws/progress") as socket:
                socket.send_json({"op": "scan"})
                while (frame := socket.receive_json())["type"] in {"progress", "heartbeat"}:
                    assert time.monotonic() < deadline, "Catalogue scan did not finish"
                    if frame["type"] == "progress":
                        assert frame["step"] == "scan"
                        progress.append(frame["pct"])
            assert frame["type"] == "complete", frame
            assert progress == [index * 100 // len(names) for index in range(len(names))]
            results = frame["result"]
            assert [row["name"] for row in results] == names
            measured = next(row for row in results if row["name"] == "AdExNeuron")
            response = client.post(
                "/api/models/simulate",
                json={"name": measured["name"], "current": 10.0, "duration": 100.0},
            )
            assert response.status_code == 200, response.text
            reference = response.json()
            assert measured["rate_hz"] == reference["stats"]["rate_hz"]
            assert measured["spike_count"] == reference["spike_count"]

            graded = next(row for row in results if row["name"] == "ThresholdLinearRateNeuron")
            observed = client.post(
                "/api/models/simulate",
                json={"name": graded["name"], "current": 10.0, "duration": 100.0},
            )
            assert observed.status_code == 200, observed.text
            graded_reference = observed.json()
            assert graded_reference["raw"]["states"]["r"][-1] > 0.0
            assert graded["spike_count"] == graded_reference["spike_count"] == 0
            assert graded["rate_hz"] == graded_reference["stats"]["rate_hz"] == 0.0


@pytest.mark.parametrize("boundary", ["worker-start", "catalogue-load", "first-progress"])
def test_disconnect_before_the_first_scan_sample_releases_the_slot(
    tmp_path: Path, boundary: str
) -> None:
    """Cancel an admitted scan before any model runs and admit another operation."""
    pause_at = {
        "worker-start": _scan_with_progress.__code__,
        "catalogue-load": list_models.__code__,
        "first-progress": _emit_progress.__code__,
    }[boundary]
    waiting = threading.Event()
    disconnected = threading.Event()
    released = threading.Event()
    finished = threading.Event()
    expired = threading.Event()
    scan_thread: int | None = None
    budget_started = threading.Event()
    sample_started = threading.Event()
    previous = threading.getprofile()

    def observe(
        frame: FrameType,
        event: Literal["call", "return", "c_call", "c_return", "c_exception"],
        arg: object,
    ) -> None:
        """Synchronize the real scan worker with the real transport closing."""
        nonlocal scan_thread
        if previous is not None:
            previous(frame, event, arg)
        code = frame.f_code
        thread = threading.get_ident()
        if event == "call":
            if code is _scan_with_progress.__code__:
                scan_thread = thread
            if code is _guard_model_scan_request.__code__ and thread == scan_thread:
                budget_started.set()
            if code is simulate_model.__code__ and thread == scan_thread:
                sample_started.set()
            if code is pause_at and thread == scan_thread and not waiting.is_set():
                waiting.set()
                if not released.wait(time_limit(15.0)):
                    expired.set()
            if code is WebSocket.close.__code__:
                disconnected.set()
        if event == "return" and code is _run_with_semaphore.__code__ and thread == scan_thread:
            finished.set()

    threading.setprofile(observe)
    try:
        with _loopback_progress_server(tmp_path) as (uri, origin):
            try:
                # The websockets client defaults to 10 seconds for the opening handshake.
                with connect(
                    uri,
                    origin=origin,
                    proxy=None,
                    open_timeout=time_limit(10.0),
                    close_timeout=time_limit(5.0),
                ) as ws:
                    ws.send(json.dumps({"op": "scan"}))
                    assert waiting.wait(time_limit(30.0)), (
                        "The live scan did not reach the requested boundary"
                    )
                    if boundary == "catalogue-load":
                        with closing(
                            HTTPConnection(
                                "127.0.0.1", urlsplit(origin).port, timeout=time_limit(5.0)
                            )
                        ) as http:
                            http.request("GET", "/api/templates")
                            response = http.getresponse()
                            assert response.status == 200
                            assert json.loads(response.read())
                assert disconnected.wait(time_limit(10.0)), (
                    "The server did not observe the disconnected peer"
                )
                released.set()
                assert finished.wait(time_limit(10.0)) and not expired.is_set()
                assert not sample_started.is_set()
                assert budget_started.is_set() == (boundary == "first-progress")
                threading.setprofile(previous)
                _complete_tcp_heatmap(uri, origin)
            finally:
                released.set()
    finally:
        threading.setprofile(previous)
