# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Peers that leave a Studio progress stream

"""A peer may leave the progress stream at any point, and the handler ends without an error."""

from __future__ import annotations

import json
import queue
import socket
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Literal

import pytest
import uvicorn
from fastapi import FastAPI, WebSocket
from starlette.types import ASGIApp, Message, Receive, Scope, Send
from websockets.sync.client import connect

from sc_neurocore.studio.progress import ws_progress_handler

from tools.host_limits import time_limit

_SWEEP = {
    "model_name": "Izhikevich2007Neuron",
    "param_x": "a",
    "x_min": 0.01,
    "x_max": 0.08,
    "x_steps": 2,
    "param_y": "b",
    "y_min": -8.0,
    "y_max": 4.0,
    "y_steps": 1,
    "duration": 10.0,
    "current": 500.0,
    "dt": 0.1,
}
_HEATMAP = json.dumps({"op": "heatmap", "config": _SWEEP})
# The stream sends a heartbeat after a second without news. A point of 100,000 steps, the most
# that one run may take, keeps the worker busy for several seconds.
_SLOW_HEATMAP = json.dumps({"op": "heatmap", "config": {**_SWEEP, "duration": 10_000.0}})


def _said(message: Message) -> str:
    """Return the type of a frame of the stream, or ``close`` for the closing message."""
    if message["type"] == "websocket.close":
        return "close"
    return str(json.loads(message["text"])["type"]) if "text" in message else message["type"]


class _LeavingPeer:
    """Hold one outbound frame back until the transport reports that the peer has left.

    Parameters
    ----------
    app : ASGIApp
        The application under the server.
    held : str
        Type of the frame, ``close``, or an empty string to hold nothing.
    """

    def __init__(self, app: ASGIApp, held: str) -> None:
        """Remember the application and the frame to hold."""
        self._app = app
        self._held = held
        self.waiting = threading.Event()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Pass everything on; the held frame goes to the real transport after the peer left."""
        if scope["type"] != "websocket":
            await self._app(scope, receive, send)
            return

        async def forward(message: Message) -> None:
            """Send ``message``, the held one only once its reader is gone."""
            if message["type"] != "websocket.accept" and _said(message) == self._held:
                self.waiting.set()
                assert (await receive())["type"] == "websocket.disconnect"
            await send(message)

        await self._app(scope, receive, forward)


@contextmanager
def _served(held: str) -> Iterator[tuple[str, _LeavingPeer, queue.Queue[str]]]:
    """Serve the handler alone and report how each of its runs ended."""
    app = FastAPI()
    ended: queue.Queue[str] = queue.Queue()
    # Only this one of the server's protocols refuses to close for a peer that is gone.
    protocol: Literal["auto", "websockets"] = "websockets" if held == "close" else "auto"

    @app.websocket("/progress")
    async def progress(websocket: WebSocket) -> None:
        """Run the handler as Studio does, without the guard of the Studio route."""
        await websocket.accept()
        try:
            await ws_progress_handler(websocket)
        except Exception as exc:
            ended.put(type(exc).__name__)
            raise
        ended.put("returned")

    peer = _LeavingPeer(app, held)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        server = uvicorn.Server(
            uvicorn.Config(peer, log_level="critical", loop="asyncio", ws=protocol)
        )
        worker = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        worker.start()
        try:
            deadline = time.monotonic() + time_limit(15.0)
            while not server.started:
                assert worker.is_alive() and time.monotonic() < deadline, "Server did not start"
                time.sleep(0.02)
            yield f"ws://127.0.0.1:{listener.getsockname()[1]}/progress", peer, ended
        finally:
            server.should_exit = True
            worker.join(timeout=time_limit(15.0))
            assert not worker.is_alive(), "Server did not stop"


def test_a_peer_that_leaves_before_its_request_ends_the_handler_quietly() -> None:
    """The handler waits for a request and returns when the peer closes instead."""
    with _served("") as (uri, _, ended):
        with connect(uri, proxy=None, close_timeout=time_limit(5.0)):
            pass
        assert ended.get(timeout=time_limit(10.0)) == "returned"


@pytest.mark.parametrize(
    ("request_text", "held"),
    [
        (_HEATMAP, "progress"),
        (_HEATMAP, "complete"),
        (_HEATMAP, "close"),
        (_SLOW_HEATMAP, "heartbeat"),
        ("{}", "error"),
        ("{}", "close"),
    ],
    ids=["progress", "result", "closing", "heartbeat", "refusal", "closing-a-refusal"],
)
@pytest.mark.filterwarnings(
    "ignore:The `websockets` implementation is deprecated",
    "ignore:websockets.legacy is deprecated:DeprecationWarning",
    "ignore:remove second argument of ws_handler:DeprecationWarning",
)
def test_a_peer_that_leaves_during_an_answer_ends_the_handler_quietly(
    request_text: str, held: str
) -> None:
    """Each frame and each closing message can meet a peer that is gone."""
    with _served(held) as (uri, peer, ended):
        with connect(uri, proxy=None, close_timeout=time_limit(5.0)) as socket_of_peer:
            socket_of_peer.send(request_text)
            assert peer.waiting.wait(time_limit(15.0)), f"The handler sent no {held}"
        assert ended.get(timeout=time_limit(10.0)) == "returned"
