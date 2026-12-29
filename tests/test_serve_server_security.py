# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — SpikeServer security and Slowloris resilience tests

"""Real-socket security witnesses for SpikeServer Slowloris, CSRF, Unicode, and auth."""

from __future__ import annotations

from collections.abc import Iterator
import http.client
import json
import socket
from typing import Any

import pytest

from sc_neurocore.serve.server import ServeRefusal, SpikeServer
from tools.host_limits import time_limit


class _EchoNetwork:
    """Minimal stateful network for real HTTP integration testing."""

    def __init__(self) -> None:
        self.resets = 0

    def step(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Echo received vectors."""
        return {name: list(values) for name, values in inputs.items()}

    def reset(self) -> None:
        """Record one reset."""
        self.resets += 1


@pytest.fixture()
def running_server() -> Iterator[tuple[SpikeServer, _EchoNetwork, int]]:
    """Run a real SpikeServer on an ephemeral loopback port."""
    network = _EchoNetwork()
    server = SpikeServer(network, port=0, max_body_bytes=512, request_timeout=time_limit(300))
    server.start(blocking=False)
    assert server._server is not None
    port = int(server._server.server_address[1])
    try:
        yield server, network, port
    finally:
        server.stop()


def _request(
    port: int,
    method: str,
    path: str,
    *,
    body: bytes = b"",
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], dict[str, Any]]:
    """Execute one real HTTP request against loopback ``port``."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=time_limit(300))
    req_headers = dict(headers or {})
    if method == "POST" and "Content-Length" not in req_headers and body:
        req_headers["Content-Length"] = str(len(body))
    conn.request(method, path, body=body, headers=req_headers)
    resp = conn.getresponse()
    raw = resp.read()
    hdrs = {k.lower(): v for k, v in resp.getheaders()}
    conn.close()
    return resp.status, hdrs, json.loads(raw or b"{}")


def test_slowloris_connection_does_not_block_other_clients(
    running_server: tuple[SpikeServer, _EchoNetwork, int],
) -> None:
    """A stalled TCP client cannot freeze concurrent /health or /step requests."""
    _server, _network, port = running_server
    stalled = socket.create_connection(("127.0.0.1", port), timeout=time_limit(300))
    try:
        # Send only a partial HTTP request line and never finish headers.
        stalled.sendall(b"POST /step HTTP/1.1\r\nHost: 127.0.0.1\r\n")
        status, headers, payload = _request(port, "GET", "/health")
        assert status == 200
        assert payload == {"status": "ok"}
        assert headers["x-content-type-options"] == "nosniff"
        # The stalled request is still open: the server neither answered it nor gave it up.
        stalled.setblocking(False)
        with pytest.raises(BlockingIOError):
            stalled.recv(1)
    finally:
        stalled.close()


def test_non_ascii_content_length_returns_400_instead_of_crashing(
    running_server: tuple[SpikeServer, _EchoNetwork, int],
) -> None:
    """Unicode digits like superscript '2' in Content-Length return HTTP 400 cleanly."""
    _server, _network, port = running_server
    sock = socket.create_connection(("127.0.0.1", port), timeout=time_limit(300))
    try:
        raw_req = (
            f"POST /step HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{port}\r\n"
            f"Content-Length: \u00b2\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("latin-1")
        sock.sendall(raw_req)
        chunks: list[bytes] = []
        while chunk := sock.recv(4096):
            chunks.append(chunk)
        reply = b"".join(chunks).decode("utf-8", errors="replace")
        assert reply.startswith("HTTP/1.0 400") or reply.startswith("HTTP/1.1 400")
        assert "Content-Length must be a non-negative integer." in reply
    finally:
        sock.close()


def test_cross_origin_csrf_and_untrusted_host_are_refused(
    running_server: tuple[SpikeServer, _EchoNetwork, int],
) -> None:
    """Refuse cross-origin POST /reset, cross-site Sec-Fetch-Site, and DNS-rebinding Host."""
    _server, network, port = running_server

    status, _, payload = _request(
        port,
        "POST",
        "/reset",
        headers={"Origin": "https://evil.example"},
    )
    assert status == 403
    assert "Cross-origin" in payload["error"]
    assert network.resets == 0

    status2, _, payload2 = _request(
        port,
        "POST",
        "/reset",
        headers={"Sec-Fetch-Site": "cross-site"},
    )
    assert status2 == 403
    assert "Cross-site" in payload2["error"]
    assert network.resets == 0

    status3, _, payload3 = _request(
        port,
        "GET",
        "/info",
        headers={"Host": "rebind.evil.example"},
    )
    assert status3 == 403
    assert "Host" in payload3["error"]

    # Malformed Host / Origin headers fail closed with 403 rather than crashing.
    status_bad_host, _, _ = _request(
        port,
        "GET",
        "/health",
        headers={"Host": "[::1:bad"},
    )
    assert status_bad_host == 403

    status_bad_origin, _, _ = _request(
        port,
        "POST",
        "/reset",
        headers={"Origin": "http://[::1:bad"},
    )
    assert status_bad_origin == 403

    # HTTP/1.0 request with no Host header still succeeds on /health.
    sock = socket.create_connection(("127.0.0.1", port), timeout=time_limit(300))
    try:
        sock.sendall(b"GET /health HTTP/1.0\r\n\r\n")
        chunks: list[bytes] = []
        while chunk := sock.recv(4096):
            chunks.append(chunk)
        reply = b"".join(chunks).decode("utf-8", errors="replace")
        assert reply.startswith("HTTP/1.0 200")
    finally:
        sock.close()

    # Same-origin loopback Origin is permitted cleanly.
    ok_status, _, _ = _request(
        port,
        "POST",
        "/reset",
        headers={"Origin": f"http://127.0.0.1:{port}", "Sec-Fetch-Site": "same-origin"},
    )
    assert ok_status == 200
    assert network.resets == 1


def test_bearer_auth_and_fail_closed_non_loopback_binding() -> None:
    """Require auth_token on non-loopback binds and enforce constant-time Bearer checks."""
    with pytest.raises(ServeRefusal, match="auth_token"):
        SpikeServer(_EchoNetwork(), host="0.0.0.0", port=0)

    with pytest.raises(ServeRefusal, match="auth_token"):
        SpikeServer(_EchoNetwork(), port=0, auth_token="   ")

    with pytest.raises(ServeRefusal, match="request_timeout"):
        SpikeServer(_EchoNetwork(), port=0, request_timeout=0.0)  # expires: zero is refused

    with pytest.raises(ServeRefusal, match="request_timeout"):
        SpikeServer(_EchoNetwork(), port=0, request_timeout=True)

    network = _EchoNetwork()
    server = SpikeServer(network, port=0, auth_token="secret-spike-token")
    server.start(blocking=False)
    assert server._server is not None
    port = int(server._server.server_address[1])
    try:
        # /health remains reachable for liveness probes.
        assert _request(port, "GET", "/health")[0] == 200

        # Protected endpoints refuse missing, non-Bearer, or wrong bearer tokens.
        assert _request(port, "GET", "/info")[0] == 401
        assert _request(port, "GET", "/unknown")[0] == 401
        assert (
            _request(
                port,
                "GET",
                "/info",
                headers={"Authorization": "Basic dXNlcjpwYXNz"},
            )[0]
            == 401
        )
        assert (
            _request(
                port,
                "POST",
                "/reset",
                headers={"Authorization": "Bearer wrong-token"},
            )[0]
            == 401
        )
        assert network.resets == 0

        # Correct token succeeds on /info, /step, and /reset.
        auth = {"Authorization": "Bearer secret-spike-token"}
        assert _request(port, "GET", "/info", headers=auth)[0] == 200
        step_status, _, step_body = _request(
            port,
            "POST",
            "/step",
            body=json.dumps({"inputs": {"a": [1.0]}}).encode(),
            headers=auth,
        )
        assert step_status == 200
        assert step_body["timestep"] == 1
        assert _request(port, "POST", "/reset", headers=auth)[0] == 200
        assert network.resets == 1
    finally:
        server.stop()
        # Stopping an already-stopped server is a clean no-op.
        server.stop()

    # Non-loopback binding succeeds when auth_token is explicitly supplied.
    non_loopback_net = _EchoNetwork()
    non_loopback = SpikeServer(
        non_loopback_net,
        host="0.0.0.0",
        port=0,
        auth_token="cluster-token",
    )
    non_loopback.start(blocking=False)
    assert non_loopback._server is not None
    nl_port = int(non_loopback._server.server_address[1])
    try:
        assert _request(nl_port, "GET", "/health", headers={"Host": "node01.internal"})[0] == 200
        assert _request(nl_port, "POST", "/reset")[0] == 401
        assert (
            _request(
                nl_port,
                "POST",
                "/reset",
                headers={
                    "Authorization": "Bearer cluster-token",
                    "Origin": "https://dashboard.internal",
                },
            )[0]
            == 200
        )
        assert non_loopback_net.resets == 1
    finally:
        non_loopback.stop()
