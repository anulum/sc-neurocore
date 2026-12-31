# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Studio progress characterise progress

"""Stream a characterisation from the real server and leave it in the middle."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from types import FrameType
from typing import Literal

from starlette.testclient import TestClient
from starlette.websockets import WebSocket
from websockets.sync.client import connect

from sc_neurocore.studio.experiment_spec import run_model_analysis_sample
from tests.studio_progress_support import client as client
from tests.test_studio_progress_heatmap_progress import (
    _complete_tcp_heatmap,
    _loopback_progress_server,
)
from tools.host_limits import time_limit

REQUEST = {
    "op": "characterize",
    "config": {"name": "LapicqueNeuron", "current": 2.0, "duration": 20.0, "params": {"tau": 10.0}},
}


def test_every_sample_is_announced_before_the_result(client: TestClient) -> None:
    """One baseline, twenty currents and two probes of the one parameter lead to the result."""
    with client.websocket_connect("/ws/progress") as peer:
        peer.send_json(REQUEST)
        announced = []
        while (frame := peer.receive_json())["type"] in {"progress", "heartbeat"}:
            if frame["type"] == "progress":
                announced.append((frame["step"], frame["pct"], frame["msg"]))
    messages = [
        ("trace", "Running baseline simulation"),
        *(("fi_curve", f"f-I curve {point}/20") for point in range(1, 21)),
        *(("sensitivity", "Sensitivity 1/1: tau") for _ in range(2)),
    ]
    assert announced == [
        (step, index * 100 // 23, text) for index, (step, text) in enumerate(messages)
    ]
    assert (frame["type"], frame["pct"]) == ("complete", 100)
    result = frame["result"]
    assert result["base_run"]["rate_hz"] == 100.0
    assert len(result["fi_curve"]["currents"]) == 20
    assert [row["param"] for row in result["sensitivity"]] == ["tau"]


def test_a_peer_that_leaves_stops_the_characterisation(tmp_path: Path) -> None:
    """No sample starts after the disconnect, and the next operation finds the slot free."""
    sampling, released, disconnected = threading.Event(), threading.Event(), threading.Event()
    workers: list[threading.Thread] = []
    previous = threading.getprofile()

    def observe(
        frame: FrameType,
        event: Literal["call", "return", "c_call", "c_return", "c_exception"],
        arg: object,
    ) -> None:
        """Hold the first sample until the server has seen the peer leave."""
        if previous is not None:
            previous(frame, event, arg)
        if event != "call":
            return
        if frame.f_code is run_model_analysis_sample.__code__:
            workers.append(threading.current_thread())
            sampling.set()
            released.wait(time_limit(60.0))
        if frame.f_code is WebSocket.close.__code__:
            disconnected.set()

    threading.setprofile(observe)
    try:
        with _loopback_progress_server(tmp_path) as (uri, origin):
            try:
                with connect(uri, origin=origin, proxy=None) as peer:
                    peer.send(json.dumps(REQUEST))
                    assert sampling.wait(time_limit(60.0)), "The worker reached no sample"
                assert disconnected.wait(time_limit(60.0)), "The server kept the peer"
                released.set()
                workers[0].join(time_limit(60.0))
                assert not workers[0].is_alive()
                assert len(workers) == 1
                threading.setprofile(previous)
                _complete_tcp_heatmap(uri, origin)
            finally:
                released.set()
    finally:
        threading.setprofile(previous)
