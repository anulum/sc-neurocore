# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio browser session limits

"""Admission, replacement, expiry and audit of real Studio browser sessions."""

from __future__ import annotations

import json
import secrets
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Barrier
from typing import Any

import pytest
from starlette.testclient import TestClient

from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform.identity import make_browser_user_password_verifier
from sc_neurocore.studio.platform.policy import Principal
from sc_neurocore.studio.platform.sessions import (
    StudioBrowserSessionCapacityError,
    StudioBrowserSessionManager,
)
from sc_neurocore.studio.platform.settings import (
    StudioRuntimeSettings,
    build_default_studio_runtime_settings,
)
from tools.host_limits import time_limit

LOGIN = "/api/studio/auth/login"
CURRENT = "/api/studio/auth/session"
ORIGIN = "https://studio.example.test"
TOTAL = "SC_NEUROCORE_STUDIO_BROWSER_MAX_SESSIONS"
PERSONAL = "SC_NEUROCORE_STUDIO_BROWSER_MAX_SESSIONS_PER_PRINCIPAL"


@pytest.mark.parametrize("bad", [True, False, 0, -1, 1.5, "16"])
def test_session_capacity_must_be_a_positive_integer(bad: Any) -> None:
    """Direct settings and standalone managers accept the same count types."""
    for field in ("max_sessions", "max_sessions_per_principal"):
        with pytest.raises(ValueError, match=field):
            StudioBrowserSessionManager(ttl_seconds=60, **{field: bad})
        with pytest.raises(ValueError, match=field):
            StudioRuntimeSettings(**{f"browser_{field}": bad})


@pytest.mark.parametrize("bad", [True, False, "60", float("nan"), float("inf"), -1, 0])
def test_session_lifetime_must_be_a_positive_finite_number(bad: Any) -> None:
    """Reject invalid lifetimes at each entry point before allocating a session."""
    with pytest.raises(ValueError, match="browser session TTL"):
        StudioBrowserSessionManager(ttl_seconds=bad)
    with pytest.raises(ValueError, match="browser session TTL"):
        StudioRuntimeSettings(browser_session_ttl_seconds=bad)


def test_session_limits_from_environment() -> None:
    """Check defaults, explicit counts and refusal of unusable combinations."""
    for source in ({}, {TOTAL: " ", PERSONAL: ""}):
        defaults = build_default_studio_runtime_settings(source)
        assert (defaults.browser_max_sessions, defaults.browser_max_sessions_per_principal) == (
            1024,
            16,
        )
    custom = build_default_studio_runtime_settings({TOTAL: "11", PERSONAL: " 3 "})
    assert (custom.browser_max_sessions, custom.browser_max_sessions_per_principal) == (11, 3)
    for field in (TOTAL, PERSONAL):
        for value in ("1.5", "false", "0", "-1"):
            with pytest.raises(ValueError, match="positive integer"):
                build_default_studio_runtime_settings({field: value})
    with pytest.raises(ValueError, match="cannot exceed"):
        build_default_studio_runtime_settings({TOTAL: "2", PERSONAL: "3"})
    with pytest.raises(ValueError, match="cannot exceed"):
        StudioBrowserSessionManager(ttl_seconds=10, max_sessions=1, max_sessions_per_principal=2)


def test_session_expiry_and_replacement_share_one_order() -> None:
    """Keep issue order on ties and use the next live expiry to advise the caller."""
    now = datetime(2026, 12, 1, tzinfo=timezone.utc)
    manager = StudioBrowserSessionManager(
        ttl_seconds=10, clock=lambda: now, max_sessions=3, max_sessions_per_principal=2
    )
    anna, bob, cam = (
        Principal(principal_id=name, roles=frozenset({"studio.viewer"}))
        for name in ("anna", "bob", "cam")
    )
    first = manager.issue(anna)
    second = manager.issue(anna)
    now += timedelta(seconds=2)
    other = manager.issue(bob)
    latest = manager.issue(anna)
    assert not manager.public_session(f"Bearer {first.bearer_token}")["authenticated"]
    for session in (second, other, latest):
        assert manager.public_session(f"Bearer {session.bearer_token}")["authenticated"]
    now += timedelta(seconds=7, milliseconds=900)
    with pytest.raises(StudioBrowserSessionCapacityError) as full:
        manager.issue(cam)
    assert full.value.principal_id == "cam"
    assert full.value.retry_after_seconds == 1
    now = second.expires_at_utc
    manager.issue(cam)
    assert manager.revoke_principal("anna") == 1
    assert manager.revoke_principal("bob") == 1
    assert manager.revoke_principal("cam") == 1


def test_clock_correction_can_bring_the_next_expiry_forward() -> None:
    """An earlier expiry still takes effect after the host clock moves backwards."""
    now = datetime(2026, 1, 1, 12, tzinfo=timezone.utc)
    manager = StudioBrowserSessionManager(
        ttl_seconds=600, clock=lambda: now, max_sessions=2, max_sessions_per_principal=1
    )
    first = manager.issue(Principal(principal_id="anna", roles=frozenset({"studio.viewer"})))
    now -= timedelta(seconds=1000)
    second = manager.issue(Principal(principal_id="bob", roles=frozenset({"studio.viewer"})))
    assert second.expires_at_utc < first.expires_at_utc
    now = second.expires_at_utc - timedelta(microseconds=1)
    assert manager.public_session(f"Bearer {second.bearer_token}")["authenticated"]
    now = second.expires_at_utc
    assert not manager.public_session(f"Bearer {second.bearer_token}")["authenticated"]
    assert manager.public_session(f"Bearer {first.bearer_token}")["authenticated"]


def test_sign_in_cannot_replace_a_token_already_in_use() -> None:
    """Refusing an overlapping identifier leaves the original session intact."""
    shared = secrets.token_urlsafe(32)
    manager = StudioBrowserSessionManager(
        ttl_seconds=60, token_factory=lambda: shared, max_sessions=1, max_sessions_per_principal=1
    )
    person = Principal(principal_id="anna", roles=frozenset({"studio.viewer"}))
    manager.issue(person)
    with pytest.raises(RuntimeError, match="fresh token"):
        manager.issue(person)
    assert manager.revoke_principal("anna") == 1


def test_concurrent_admission_never_borrows_another_principals_place() -> None:
    """Competing sign-ins fill exactly the available places and leave all owners intact."""
    manager = StudioBrowserSessionManager(
        ttl_seconds=600, max_sessions=3, max_sessions_per_principal=2
    )
    ready = Barrier(6, timeout=time_limit(120))

    def sign_in(person: str) -> bool:
        """Request one place for a distinct principal alongside the other callers."""
        principal = Principal(principal_id=person, roles=frozenset({"studio.viewer"}))
        ready.wait()
        try:
            manager.issue(principal)
        except StudioBrowserSessionCapacityError:
            return False
        return True

    people = [f"person-{i}" for i in range(6)]
    with ThreadPoolExecutor(max_workers=len(people)) as callers:
        admitted = list(callers.map(sign_in, people))
    assert sum(admitted) == 3
    assert [manager.revoke_principal(person) for person in people] == [int(ok) for ok in admitted]


def _browser_users(path: Path) -> dict[str, str]:
    """Create two local accounts and return their one-run login values."""
    passwords = {name: secrets.token_urlsafe(24) for name in ("anna", "bob")}
    users = [
        {
            "username": name,
            "principal_id": f"browser-{name}",
            "roles": ["studio.viewer"],
            "active": True,
            "password_pbkdf2_sha256": make_browser_user_password_verifier(password),
        }
        for name, password in passwords.items()
    ]
    path.write_text(
        json.dumps(
            {
                "schema_version": "sc-neurocore.studio.identity.v1",
                "service_accounts": [],
                "browser_users": users,
            }
        ),
        encoding="utf-8",
    )
    return passwords


def test_production_sign_in_uses_the_configured_limits_and_records_the_result(
    tmp_path: Path,
) -> None:
    """Start with environment settings, admit through HTTP and observe durable audit rows."""
    path = tmp_path / "identities.json"
    audit = tmp_path / "audit.jsonl"
    passwords = _browser_users(path)
    settings = build_default_studio_runtime_settings(
        {
            TOTAL: "2",
            PERSONAL: "2",
            "SC_NEUROCORE_STUDIO_DEPLOYMENT_PROFILE": "production",
            "SC_NEUROCORE_STUDIO_IDENTITY_FILE": str(path),
            "SC_NEUROCORE_STUDIO_AUDIT_LOG_PATH": str(audit),
            "SC_NEUROCORE_STUDIO_JOB_ROOT": str(tmp_path / "jobs"),
            "SC_NEUROCORE_STUDIO_ENFORCE_ROUTE_POLICIES": "1",
            "SC_NEUROCORE_STUDIO_ALLOW_HEADER_PRINCIPAL": "0",
            "SC_NEUROCORE_STUDIO_CORS_ORIGINS": ORIGIN,
            "SC_NEUROCORE_STUDIO_ALLOWED_HOSTS": "studio.example.test",
        }
    )
    app = create_app(settings)
    with TestClient(app, base_url=ORIGIN, headers={"Origin": ORIGIN}) as client:
        before = audit.read_bytes() if audit.is_file() else b""
        wrong_host = client.get(CURRENT, headers={"Host": "other.example.test"})
        assert wrong_host.status_code == 400
        assert "access-control-allow-origin" not in wrong_host.headers
        assert (audit.read_bytes() if audit.is_file() else b"") == before
        anna = {"username": "anna", "password": passwords["anna"]}
        bob = {"username": "bob", "password": passwords["bob"]}
        sessions = []
        for _ in range(3):
            issued = client.post(LOGIN, json=anna)
            assert issued.status_code == 200
            sessions.append({"Authorization": f"Bearer {issued.json()['access_token']}"})
        assert client.get(CURRENT, headers=sessions[0]).status_code == 401
        full = client.post(LOGIN, json=bob, headers={"X-Request-ID": "capacity-check"})
        assert full.status_code == 503
        assert full.json() == {"detail": "browser_session_capacity"}
        assert full.headers["access-control-allow-origin"] == ORIGIN
        exposed = full.headers["access-control-expose-headers"].lower().split(",")
        assert {name.strip() for name in exposed} == {"retry-after", "x-request-id"}
        assert 1 <= int(full.headers["retry-after"]) <= settings.browser_session_ttl_seconds
        assert full.headers["x-request-id"] == "capacity-check"
        for headers in sessions[1:]:
            assert client.get(CURRENT, headers=headers).json()["principal_id"] == "browser-anna"
        assert client.post("/api/studio/auth/logout", headers=sessions[1]).status_code == 200
        assert client.post(LOGIN, json=bob).status_code == 200
        assert client.get(CURRENT, headers=sessions[2]).status_code == 200
    recorded = audit.read_text(encoding="utf-8")
    rows = [json.loads(row) for row in recorded.splitlines()]
    refusals = [row for row in rows if row.get("reason") == "browser_session_capacity"]
    assert len(refusals) == 1
    refusal = refusals[0]
    assert refusal["action"] == "studio.auth.login"
    assert refusal["decision"] == "deny"
    assert refusal["principal_id"] == "browser-bob"
    assert refusal["request_id"] == "capacity-check"
    assert all(password not in recorded for password in passwords.values())
    assert all(headers["Authorization"].split()[1] not in recorded for headers in sessions)


@pytest.mark.parametrize("occupant", [None, "browser-bob", "browser-anna"])
def test_unwritten_login_decisions_leave_no_unusable_session(
    tmp_path: Path, occupant: str | None
) -> None:
    """An unwritten sign-in leaves neither a new session nor a displaced one."""
    path = tmp_path / "identities.json"
    audit = tmp_path / "audit.jsonl"
    passwords = _browser_users(path)
    app = create_app(
        StudioRuntimeSettings(
            identity_file_path=str(path),
            audit_log_path=str(audit),
            enforce_route_policies=True,
            allow_header_principal=False,
            browser_max_sessions=1,
            browser_max_sessions_per_principal=1,
        )
    )
    manager: StudioBrowserSessionManager = app.state.studio_browser_session_manager
    if occupant is not None:
        manager.issue(Principal(principal_id=occupant, roles=frozenset({"studio.viewer"})))
    login = {"username": "anna", "password": passwords["anna"]}
    with TestClient(app, base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}) as client:
        # This public route first writes the outcome of the login itself.
        audit.mkdir()
        refused = client.post(LOGIN, json=login)
        assert refused.status_code == 503
        assert refused.json() == {"detail": "audit_append_failed"}
        assert manager.revoke_principal("browser-anna") == 0
        assert manager.revoke_principal("browser-bob") == int(occupant == "browser-bob")
        audit.rmdir()
        assert client.post(LOGIN, json=login).status_code == 200
    outcome = json.loads(audit.read_text(encoding="utf-8"))
    assert outcome["decision"] == "allow"
    assert outcome["principal_id"] == "browser-anna"
