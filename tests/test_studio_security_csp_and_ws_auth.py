# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Production CSP, Content-Length, and WebSocket auth contracts

"""Verify production CSP loopback stripping, ASCII Content-Length, and WS token guards."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI
import pytest
from starlette.websockets import WebSocketDisconnect

from sc_neurocore.studio.api.frontend import mount_studio_api_docs
from sc_neurocore.studio.api.security import harden_studio_csp_for_profile
from sc_neurocore.studio.platform.identity import IDENTITY_SCHEMA_VERSION
from tests.studio_identity_support import _write_identity_file
from tests.studio_settings_support import (
    StudioRuntimeSettings,
    TestClient,
    create_app,
)


def _production_settings(
    tmp_path: Path,
    *,
    http_security_headers: dict[str, str] | None = None,
) -> StudioRuntimeSettings:
    identity_file = tmp_path / "identities.json"
    identity_file.write_text(
        json.dumps(
            {
                "schema_version": IDENTITY_SCHEMA_VERSION,
                "service_accounts": [],
                "browser_users": [],
            }
        ),
        encoding="utf-8",
    )
    if http_security_headers is not None:
        return StudioRuntimeSettings(
            deployment_profile="production",
            enforce_route_policies=True,
            allow_header_principal=False,
            identity_file_path=str(identity_file),
            audit_log_path=str(tmp_path / "audit.jsonl"),
            job_root_path=str(tmp_path / "jobs"),
            http_security_headers=http_security_headers,
        )
    return StudioRuntimeSettings(
        deployment_profile="production",
        enforce_route_policies=True,
        allow_header_principal=False,
        identity_file_path=str(identity_file),
        audit_log_path=str(tmp_path / "audit.jsonl"),
        job_root_path=str(tmp_path / "jobs"),
    )


def test_production_profile_strips_cleartext_loopback_ws_from_csp(tmp_path: Path) -> None:
    """Production responses never advertise cleartext loopback WebSocket connect-src."""
    app = create_app(runtime_settings=_production_settings(tmp_path))
    client = TestClient(app, base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"})

    response = client.get("/api/health")
    csp = response.headers["content-security-policy"]

    assert response.status_code == 200
    assert "ws://127.0.0.1" not in csp
    assert "ws://localhost" not in csp
    assert "connect-src 'self'" in csp


def test_development_profile_retains_loopback_ws_in_csp() -> None:
    """Development responses keep loopback WebSocket origins for local UI dev servers."""
    client = TestClient(
        create_app(), base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}
    )

    csp = client.get("/api/health").headers["content-security-policy"]

    assert "ws://127.0.0.1:*" in csp
    assert "ws://localhost:*" in csp


def test_production_docs_csp_strips_loopback_ws_while_keeping_hashes(tmp_path: Path) -> None:
    """Interactive docs mounted on a production app strip cleartext loopback WS directives."""
    app = FastAPI(docs_url=None, redoc_url=None)
    settings = _production_settings(tmp_path)
    app.state.studio_runtime_settings = settings
    mount_studio_api_docs(app, security_headers=settings.http_security_headers)
    client = TestClient(app, base_url="http://127.0.0.1")

    for path in ("/docs", "/redoc"):
        response = client.get(path)
        assert response.status_code == 200
        csp = response.headers["content-security-policy"]
        assert "ws://127.0.0.1" not in csp
        assert "ws://localhost" not in csp
        assert "connect-src 'self'" in csp


def test_harden_studio_csp_for_profile_handles_loopback_ports_ipv6_and_empty_connect() -> None:
    """Production CSP helper strips IPv4, IPv6, and explicit-port loopback ws:// entries."""
    custom = (
        "default-src 'self'; ; "
        "connect-src ws://127.0.0.1:8001 ws://localhost/ws ws://[::1]:8001 wss://studio.example; "
        "object-src 'none'"
    )
    hardened = harden_studio_csp_for_profile(custom, deployment_profile="production")
    assert "ws://" not in hardened
    assert "connect-src wss://studio.example" in hardened
    assert "object-src 'none'" in hardened

    only_loopback = "default-src 'self'; connect-src ws://127.0.0.1:* ws://localhost:*"
    restored = harden_studio_csp_for_profile(only_loopback, deployment_profile="production")
    assert restored == "default-src 'self'; connect-src 'self'"

    assert harden_studio_csp_for_profile(custom, deployment_profile="development") == custom


def test_production_rejects_crlf_security_header_injection(tmp_path: Path) -> None:
    """Security header middleware drops control-character header values instead of emitting them."""
    settings = _production_settings(
        tmp_path,
        http_security_headers={
            "x-custom-safe": "ok",
            "x-bad-val": "good\r\nX-Injected: yes",
            "x-bad\nname": "nope",
        },
    )
    app = create_app(runtime_settings=settings)
    client = TestClient(app, base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"})

    response = client.get("/api/health")

    assert response.status_code == 200
    assert response.headers["x-custom-safe"] == "ok"
    assert "x-bad-val" not in response.headers
    assert "x-injected" not in response.headers
    assert "connect-src 'self'" in response.headers["content-security-policy"]
    assert "ws://127.0.0.1" not in response.headers["content-security-policy"]


@pytest.mark.parametrize(
    "bad_length", [b"-1", b"abc", b"10, 20", "\u0661\u0660".encode(), "\u00b2".encode("latin-1")]
)
def test_malformed_content_length_is_refused(bad_length: bytes) -> None:
    """Malformed Content-Length headers fail closed with HTTP 400."""
    client = TestClient(
        create_app(StudioRuntimeSettings(max_request_body_bytes=1024)),
        base_url="http://127.0.0.1",
        headers={"sec-fetch-site": "none"},
    )

    response = client.get("/api/health", headers={b"content-length": bad_length})

    assert response.status_code == 400
    assert response.json() == {"detail": "invalid_content_length"}


@pytest.mark.parametrize(
    ("length", "status"), [("   ", 200), (" 42 ", 200), ("1024", 200), (" 1025 ", 413)]
)
def test_a_declared_length_is_read_without_its_blanks(length: str, status: int) -> None:
    """A blank length declares nothing, and a number is compared with the limit of the request."""
    client = TestClient(
        create_app(StudioRuntimeSettings(max_request_body_bytes=1024)),
        base_url="http://127.0.0.1",
        headers={"sec-fetch-site": "none"},
    )
    response = client.get("/api/health", headers={"content-length": length})
    assert response.status_code == status


#: The address of the progress socket on this host, and the page that opens it.
_PROGRESS = "ws://127.0.0.1:8001/ws/progress"


def _progress_client(tmp_path: Path, token: str) -> TestClient:
    """Serve the Studio to one service account whose token has the given text."""
    identity_file = tmp_path / "identities.json"
    _write_identity_file(identity_file, token)
    return TestClient(
        create_app(
            runtime_settings=StudioRuntimeSettings(
                enforce_route_policies=True,
                allow_header_principal=False,
                identity_file_path=str(identity_file),
                audit_log_path=str(tmp_path / "audit.jsonl"),
                job_root_path=str(tmp_path / "jobs"),
            )
        )
    )


def _reasons(tmp_path: Path) -> list[tuple[str, str]]:
    """Return the decision and the reason of every request that the audit log holds."""
    rows = (tmp_path / "audit.jsonl").read_text(encoding="utf-8").splitlines()
    return [(row["decision"], row["reason"]) for row in map(json.loads, rows)]


@pytest.mark.parametrize("carrier", ["sec-websocket-protocol", "authorization"])
def test_a_websocket_is_opened_with_the_token_of_an_account(tmp_path: Path, carrier: str) -> None:
    """A browser carries the token in a subprotocol, another client in its own header."""
    token = "-".join(["words", "of", "one.account"])
    text = {
        "sec-websocket-protocol": f"studio-auth, studio-bearer.{token}",
        "authorization": f"Bearer {token}",
    }[carrier]
    client = _progress_client(tmp_path, token)
    with client.websocket_connect(
        _PROGRESS, headers={"origin": "http://127.0.0.1:8001", carrier: text}
    ) as socket:
        chosen = socket.accepted_subprotocol
        socket.send_json({"op": "nonexistent"})
        assert "Unknown op" in socket.receive_json()["msg"]
    assert chosen == ("studio-auth" if carrier == "sec-websocket-protocol" else None)
    assert _reasons(tmp_path) == [("allow", "authorized")]


@pytest.mark.parametrize(
    ("carrier", "token"),
    [
        ("sec-websocket-protocol", ""),
        ("sec-websocket-protocol", "tok with space"),
        ("sec-websocket-protocol", "tok\r\nX-Injected: 1"),
        ("sec-websocket-protocol", "tok\x00null"),
        ("sec-websocket-protocol", "tok_\u00e9"),
        ("sec-websocket-protocol", "a" * 4097),
        ("authorization", "ok\r\nbad"),
        ("authorization", "ok\x00bad"),
    ],
)
def test_a_malformed_token_opens_nothing_even_for_its_account(
    tmp_path: Path, carrier: str, token: str
) -> None:
    """An account whose token has such a text exists, and the connection is still refused."""
    prefix = "studio-auth, studio-bearer." if carrier == "sec-websocket-protocol" else "Bearer "
    client = _progress_client(tmp_path, token)
    headers = {"origin": "http://127.0.0.1:8001", carrier: (prefix + token).encode("latin-1")}
    with (
        pytest.raises(WebSocketDisconnect) as refused,
        client.websocket_connect(_PROGRESS, headers=headers),
    ):
        pass
    assert refused.value.code == 1008
    reason = "missing_principal" if carrier.startswith("sec-") else "invalid_identity_token"
    assert _reasons(tmp_path) == [("deny", reason)]
