# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Local LLM HTTP response test support

"""A language model server on the loopback address, for the tests of the bridge that asks it."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


@dataclass
class LocalModel:
    """What a running server is reached by and what it was asked.

    Attributes
    ----------
    base_url : str
        Address of the server.
    requests : list
        Path and decoded body of each request, in order.
    """

    base_url: str
    requests: list[tuple[str, dict[str, Any]]] = field(default_factory=list)

    @property
    def prompts(self) -> list[str]:
        """The user's text of each request."""
        return [body["messages"][-1]["content"] for _, body in self.requests]


@contextmanager
def local_model(answer: object, *, status: int = 200) -> Iterator[LocalModel]:
    """Serve one answer to every request until the block ends.

    Parameters
    ----------
    answer : object
        The body: bytes as they are, anything else as JSON.
    status : int
        HTTP status of the answer.

    Yields
    ------
    LocalModel
        The address and the requests so far.
    """
    body = answer if isinstance(answer, bytes) else json.dumps(answer).encode("utf-8")

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            asked = self.rfile.read(int(self.headers["Content-Length"]))
            model.requests.append((self.path, json.loads(asked)))
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            del format, args

    with ThreadingHTTPServer(("127.0.0.1", 0), _Handler) as server:
        model = LocalModel(f"http://127.0.0.1:{server.server_port}")
        thread = threading.Thread(target=server.serve_forever, args=(0.02,))
        thread.start()
        try:
            yield model
        finally:
            server.shutdown()
            thread.join()


__all__ = ["LocalModel", "local_model"]
