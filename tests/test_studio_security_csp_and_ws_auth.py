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

from sc_neurocore.studio.api.frontend import mount_studio_api_docs
from sc_neurocore.studio.api.security import (
    _effective_studio_security_headers,
    _parse_studio_content_length,
    _studio_websocket_accept_subprotocol,
    _studio_websocket_authorization_from_headers,
    harden_studio_csp_for_profile,
)
from sc_neurocore.studio.platform.identity import IDENTITY_SCHEMA_VERSION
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
    effective = _effective_studio_security_headers({"X-Safe": "1"}, deployment_profile="production")
    assert effective["x-safe"] == "1"
    assert "ws://127.0.0.1" not in effective["content-security-policy"]


@pytest.mark.parametrize("bad_length", ["-1", "abc", "10, 20"])
def test_malformed_content_length_is_refused(bad_length: str) -> None:
    """Malformed Content-Length headers fail closed with HTTP 400."""
    client = TestClient(
        create_app(StudioRuntimeSettings(max_request_body_bytes=1024)),
        base_url="http://127.0.0.1",
        headers={"sec-fetch-site": "none"},
    )

    response = client.get("/api/health", headers={"content-length": bad_length})

    assert response.status_code == 400
    assert response.json() == {"detail": "invalid_content_length"}


def test_parse_studio_content_length_rejects_non_ascii_digits() -> None:
    """Only ASCII unsigned decimal digits are accepted as Content-Length values."""
    assert _parse_studio_content_length(None) == (None, True)
    assert _parse_studio_content_length("   ") == (None, True)
    assert _parse_studio_content_length(" 42 ") == (42, True)
    assert _parse_studio_content_length("١٠") == (None, False)
    assert _parse_studio_content_length("-5") == (None, False)


def test_websocket_subprotocol_token_rejects_whitespace_control_non_ascii_and_oversized() -> None:
    """Malformed studio-bearer subprotocols fail closed and never echo back as accepted."""
    valid = {"sec-websocket-protocol": "studio-auth, studio-bearer.tok_ABC-123.xyz"}
    assert _studio_websocket_authorization_from_headers(valid) == "Bearer tok_ABC-123.xyz"
    assert _studio_websocket_accept_subprotocol(valid) == "studio-auth"

    for bad_token in (
        "",
        "tok with space",
        "tok\r\nX-Injected: 1",
        "tok\x00null",
        "tok_non_ascii_é",
        "a" * 4097,
    ):
        headers = {"sec-websocket-protocol": f"studio-auth, studio-bearer.{bad_token}"}
        assert _studio_websocket_authorization_from_headers(headers) is None
        assert _studio_websocket_accept_subprotocol(headers) == "studio-auth"

    assert (
        _studio_websocket_authorization_from_headers({"authorization": "Bearer ok\r\nbad"}) is None
    )
    assert (
        _studio_websocket_authorization_from_headers({"authorization": "Bearer good-tok"})
        == "Bearer good-tok"
    )
    assert _studio_websocket_authorization_from_headers({}) is None
