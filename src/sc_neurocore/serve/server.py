# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Streaming SNN inference server

"""Real-time SNN inference server over HTTP/JSON.

Accepts spike events via POST requests, runs the SNN network for one
timestep per event batch, and returns output spike events. Designed
for real-time applications: robotics, BCI, event cameras.

Usage:
    sc-neurocore serve model.nir --port 8001

    # Client sends:
    POST /step {"inputs": {"input": [1.0, 0.0, 0.5]}}

    # Server returns:
    {"outputs": {"output": [0.0, 1.0]}, "timestep": 42}
"""

from __future__ import annotations

import hmac
import json
import math
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

import numpy as np

from sc_neurocore.refusals import AuthoredRefusal

DEFAULT_MAX_BODY_BYTES = 1 << 20
"""The largest ``/step`` request body the server reads, in bytes, unless a server is given another limit."""

DEFAULT_REQUEST_TIMEOUT_SECONDS = 10.0
"""Default per-connection socket timeout in seconds to bound stalled clients."""

STEP_FAILED = "The network step failed."
"""The fixed answer to any fault inside a step that is not a deliberate refusal."""

STEP_NOT_FINITE = "The network step gave a value that is not a finite number."
"""The answer to a step whose result JSON cannot hold, because it is NaN or an infinity."""

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


class _BoundedThreadingHTTPServer(ThreadingHTTPServer):
    """Multi-threaded HTTP server with daemon worker threads for Slowloris resilience."""

    daemon_threads = True
    allow_reuse_address = True


def _host_without_port(raw_host: str) -> str:
    """Extract the normalised hostname from an HTTP ``Host`` header value."""
    try:
        parsed = urlparse(f"http://{raw_host.strip()}")
    except ValueError:
        return ""
    return (parsed.hostname or "").lower()


def _is_trusted_host(host_header: str | None, *, bind_host: str) -> bool:
    """Validate the ``Host`` header against loopback DNS rebinding when loopback-bound."""
    if bind_host not in _LOOPBACK_HOSTS or host_header is None:
        return True
    return _host_without_port(host_header) in _LOOPBACK_HOSTS


def _is_loopback_origin(origin_header: str) -> bool:
    """Return True if an ``Origin`` header targets an HTTP(S) loopback host."""
    try:
        parsed = urlparse(origin_header.strip())
    except ValueError:
        return False
    return parsed.scheme in {"http", "https"} and (parsed.hostname or "").lower() in _LOOPBACK_HOSTS


def _bearer_matches(auth_header: str | None, expected_token: str) -> bool:
    """Compare an ``Authorization: Bearer`` header against ``expected_token`` in constant time."""
    if auth_header is None:
        return False
    scheme, separator, token = auth_header.strip().partition(" ")
    if separator != " " or scheme.lower() != "bearer":
        return False
    return hmac.compare_digest(token.strip(), expected_token)


def _json_payload(data: dict[str, Any]) -> bytes:
    """Encode one answer.

    Parameters
    ----------
    data : dict[str, Any]
        The answer.

    Returns
    -------
    bytes
        The answer as JSON in UTF-8.

    Raises
    ------
    ValueError
        If the answer holds NaN or an infinity, which JSON does not know.
    """
    return json.dumps(data, allow_nan=False).encode("utf-8")


class ServeRefusal(AuthoredRefusal):
    """A deliberate refusal of the inference server, with text written for the caller."""


def _inputs_from(data: object) -> dict[str, list[float]]:
    """Return the ``inputs`` of a decoded ``/step`` body, or refuse a malformed one.

    Parameters
    ----------
    data : object
        The decoded JSON body.

    Returns
    -------
    dict of str to list of float
        Each node name with its finite numeric values.

    Raises
    ------
    ServeRefusal
        If the body is not an object, ``inputs`` is not an object of node names, or a value is not a
        list of finite numbers.
    """
    if not isinstance(data, dict):
        raise ServeRefusal("The request body must be a JSON object.")
    inputs = data.get("inputs", {})
    if not isinstance(inputs, dict):
        raise ServeRefusal("Field 'inputs' must map node names to arrays of numbers.")
    checked: dict[str, list[float]] = {}
    for name, values in inputs.items():
        if not isinstance(values, list) or not all(
            isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
            for value in values
        ):
            raise ServeRefusal(f"Input {name!r} must be an array of finite numbers.")
        checked[name] = [float(value) for value in values]
    return checked


class SpikeServer:
    """Streaming SNN inference server.

    Parameters
    ----------
    network : Any
        The SNN to run: an object with ``step``, or a population network without projections
        whose populations carry unique non-empty string labels.
    host : str, default='127.0.0.1'
        Bind address.
    port : int, default=8001
        Listen port.
    max_body_bytes : int, default=DEFAULT_MAX_BODY_BYTES
        The largest ``/step`` request body read; a longer one is refused with 413 unread.
    request_timeout : float, default=DEFAULT_REQUEST_TIMEOUT_SECONDS
        Per-connection socket timeout in seconds to bound stalled clients.
    auth_token : str or None, default=None
        Optional Bearer token required on ``/step``, ``/reset``, and ``/info``. Mandatory when
        ``host`` is not a loopback address.

    Raises
    ------
    ServeRefusal
        If the network has projections without ``step``, if any served population lacks a unique
        non-empty string label, if ``max_body_bytes`` is not a positive integer, if
        ``request_timeout`` is not a finite positive number, if ``auth_token`` is empty/blank, or
        if binding a non-loopback ``host`` without ``auth_token``.
    """

    def __init__(
        self,
        network: Any,
        host: str = "127.0.0.1",
        port: int = 8001,
        *,
        max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
        request_timeout: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
        auth_token: str | None = None,
    ) -> None:
        """Validate the served network and configure the HTTP listener state."""
        if not hasattr(network, "step") and hasattr(network, "populations"):
            if getattr(network, "projections", None):
                raise ServeRefusal(
                    "A network with projections needs a step method; stepping its populations "
                    "alone would ignore every projection."
                )
            seen_labels: set[str] = set()
            for pop in network.populations:
                label = getattr(pop, "label", None)
                if not isinstance(label, str) or not label.strip():
                    raise ServeRefusal("Every served population requires a non-empty string label.")
                if label in seen_labels:
                    raise ServeRefusal(
                        f"Population label {label!r} is duplicated; every served population must "
                        "have a unique label."
                    )
                seen_labels.add(label)
        if (
            isinstance(max_body_bytes, bool)
            or not isinstance(max_body_bytes, int)
            or max_body_bytes < 1
        ):
            raise ServeRefusal("max_body_bytes must be a positive integer.")
        if (
            isinstance(request_timeout, bool)
            or not isinstance(request_timeout, (int, float))
            or not math.isfinite(float(request_timeout))
            or float(request_timeout) <= 0.0
        ):
            raise ServeRefusal("request_timeout must be a finite positive number.")
        if auth_token is not None and (not isinstance(auth_token, str) or not auth_token.strip()):
            raise ServeRefusal("auth_token must be a non-empty string.")
        if host not in _LOOPBACK_HOSTS and auth_token is None:
            raise ServeRefusal("Non-loopback SpikeServer binding requires an explicit auth_token.")
        self.network = network
        self.host = host
        self.port = port
        self.max_body_bytes = max_body_bytes
        self.request_timeout = float(request_timeout)
        self.auth_token = auth_token.strip() if auth_token is not None else None
        self._timestep = 0
        self._lock = threading.Lock()
        self._server: HTTPServer | None = None

    def reset(self) -> None:
        """Reset the network and the timestep, under the same lock as :meth:`step`."""
        with self._lock:
            self._timestep = 0
            if hasattr(self.network, "reset"):
                self.network.reset()

    def step(self, inputs: dict[str, list[float]]) -> dict[str, Any]:
        """Validate all population inputs before stepping any population and return output spikes.

        Parameters
        ----------
        inputs : dict of str to list of float
            Mapping from input node or population label to finite current values.

        Returns
        -------
        dict of str to Any
            Dictionary with ``'outputs'`` (node or population label mapped to spike values) and
            ``'timestep'``.

        Raises
        ------
        ServeRefusal
            If ``inputs`` names an unknown population, provides non-finite, boolean, or complex
            values, or supplies a vector whose length differs from ``pop.n``.
        TypeError
            If ``self.network`` exposes neither ``step`` nor ``populations``.
        """
        with self._lock:
            # SCNetwork (from NIR bridge)
            if hasattr(self.network, "step"):
                inp = {k: np.array(v) for k, v in inputs.items()}
                out = self.network.step(inp)
                self._timestep += 1
                return {
                    "outputs": {
                        k: v.tolist() if hasattr(v, "tolist") else v for k, v in out.items()
                    },
                    "timestep": self._timestep,
                }

            # Population-Projection Network (without projections)
            if hasattr(self.network, "populations"):
                populations = list(self.network.populations)
                by_label = {pop.label: pop for pop in populations}
                for name in inputs:
                    if name not in by_label:
                        raise ServeRefusal(f"Unknown input population {name!r}.")

                prepared: dict[str, np.ndarray[Any, Any]] = {}
                for pop in populations:
                    if pop.label in inputs:
                        raw_values = inputs[pop.label]
                        if not isinstance(raw_values, (list, tuple, np.ndarray)):
                            raise ServeRefusal(
                                f"Input {pop.label!r} must be an array of finite numbers."
                            )
                        if len(raw_values) != pop.n:
                            raise ServeRefusal(
                                f"Input {pop.label!r} requires {pop.n} values, "
                                f"got {len(raw_values)}."
                            )
                        arr = np.empty(pop.n, dtype=np.float64)
                        for idx, val in enumerate(raw_values):
                            if (
                                isinstance(val, bool)
                                or not isinstance(val, (int, float, np.integer, np.floating))
                                or not math.isfinite(float(val))
                            ):
                                raise ServeRefusal(
                                    f"Input {pop.label!r} must be an array of finite numbers."
                                )
                            arr[idx] = float(val)
                        prepared[pop.label] = arr
                    else:
                        prepared[pop.label] = np.zeros(pop.n, dtype=np.float64)

                results: dict[str, Any] = {}
                for pop in populations:
                    spikes = pop.step_all(prepared[pop.label])
                    results[pop.label] = spikes.tolist()
                self._timestep += 1
                return {"outputs": results, "timestep": self._timestep}

            raise TypeError(f"Unsupported network type: {type(self.network).__name__}")

    def start(self, blocking: bool = True) -> None:
        """Start the HTTP server.

        Parameters
        ----------
        blocking : bool, default=True
            If True, blocks until the server is shut down; if False, serves in a daemon thread.
        """
        server_ref = self

        class Handler(BaseHTTPRequestHandler):
            timeout = server_ref.request_timeout

            def _check_access(self, *, mutating: bool, require_auth: bool) -> bool:
                """Enforce Host, CSRF origin/fetch-site, and optional Bearer auth checks."""
                if not _is_trusted_host(self.headers.get("Host"), bind_host=server_ref.host):
                    self._respond(403, {"error": "Untrusted Host header."})
                    return False
                if mutating:
                    origin = self.headers.get("Origin")
                    if (
                        origin is not None
                        and server_ref.host in _LOOPBACK_HOSTS
                        and not _is_loopback_origin(origin)
                    ):
                        self._respond(403, {"error": "Cross-origin requests are refused."})
                        return False
                    fetch_site = self.headers.get("Sec-Fetch-Site")
                    if fetch_site is not None and fetch_site.strip().lower() == "cross-site":
                        self._respond(403, {"error": "Cross-site requests are refused."})
                        return False
                if require_auth and server_ref.auth_token is not None:
                    if not _bearer_matches(
                        self.headers.get("Authorization"), server_ref.auth_token
                    ):
                        self._respond(401, {"error": "Authentication required."})
                        return False
                return True

            def _body(self) -> bytes | None:
                """Read the request body within the server's limit, or answer 411/400/413."""
                declared = self.headers.get("Content-Length")
                if declared is None:
                    self._respond(411, {"error": "Content-Length is required."})
                    return None
                if not (declared.isascii() and declared.isdigit()):
                    self._respond(400, {"error": "Content-Length must be a non-negative integer."})
                    return None
                length = int(declared)
                if length > server_ref.max_body_bytes:
                    self.close_connection = True
                    self._respond(
                        413,
                        {"error": f"The request body exceeds {server_ref.max_body_bytes} bytes."},
                    )
                    return None
                return self.rfile.read(length)

            def do_POST(self) -> None:
                if not self._check_access(mutating=self.path != "/info", require_auth=True):
                    return
                if self.path == "/step":
                    body = self._body()
                    if body is None:
                        return
                    self._send_payload(*_step_answer(server_ref, body))
                elif self.path == "/reset":
                    server_ref.reset()
                    self._respond(200, {"status": "reset", "timestep": 0})
                elif self.path == "/info":
                    self._respond(
                        200,
                        {
                            "timestep": server_ref._timestep,
                            "type": type(server_ref.network).__name__,
                        },
                    )
                else:
                    self._respond(404, {"error": "Not found. Use /step, /reset, /info"})

            def do_GET(self) -> None:
                if self.path == "/health":
                    if not self._check_access(mutating=False, require_auth=False):
                        return
                    self._respond(200, {"status": "ok"})
                elif self.path == "/info":
                    if not self._check_access(mutating=False, require_auth=True):
                        return
                    self._respond(
                        200,
                        {
                            "timestep": server_ref._timestep,
                            "type": type(server_ref.network).__name__,
                        },
                    )
                else:
                    if not self._check_access(mutating=False, require_auth=True):
                        return
                    self._respond(404, {"error": "Not found"})

            def _respond(self, code: int, data: dict[str, Any]) -> None:
                self._send_payload(code, _json_payload(data))

            def _send_payload(self, code: int, payload: bytes) -> None:
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, format: str, *args: Any) -> None:
                pass  # suppress default logging

        self._server = _BoundedThreadingHTTPServer((self.host, self.port), Handler)

        if blocking:
            print(f"SC-NeuroCore inference server on {self.host}:{self.port}")
            print("Endpoints: POST /step, POST /reset, GET /info, GET /health")
            self._server.serve_forever()
        else:
            thread = threading.Thread(target=self._server.serve_forever, daemon=True)
            thread.start()

    def stop(self) -> None:
        """Shut down the HTTP server if running."""
        if self._server:
            self._server.shutdown()
            self._server.server_close()
            self._server = None


def _step_answer(server: SpikeServer, body: bytes) -> tuple[int, bytes]:
    """Take one step for the body of a ``/step`` request.

    Parameters
    ----------
    server : SpikeServer
        The server that holds the network.
    body : bytes
        The request as it was received.

    Returns
    -------
    tuple[int, bytes]
        The HTTP status and the encoded answer.
    """
    try:
        inputs = _inputs_from(json.loads(body))
    except ServeRefusal as refusal:
        return 400, _json_payload({"error": str(refusal)})
    except (UnicodeDecodeError, json.JSONDecodeError):
        return 400, _json_payload({"error": "The request body is not valid JSON."})
    try:
        result = server.step(inputs)
    except ServeRefusal as refusal:
        return 400, _json_payload({"error": str(refusal)})
    # Every other fault gets the fixed answer; its text stays inside the server.
    except Exception:
        return 500, _json_payload({"error": STEP_FAILED})
    try:
        return 200, _json_payload(result)
    except ValueError:
        return 500, _json_payload({"error": STEP_NOT_FINITE})
