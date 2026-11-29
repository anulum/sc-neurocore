# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Security regression tests for Studio login throttling and lock isolation

"""Per-client login-throttle isolation and non-blocking password verification tests."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI
import pytest
from starlette.testclient import TestClient

from sc_neurocore.studio.api import build_studio_routers
from sc_neurocore.studio.api.runtime import StudioApiContext, build_studio_api_context
from sc_neurocore.studio.api.security import install_studio_security_middleware
from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform import (
    StudioBrowserLoginThrottle,
    StudioIdentityAuthenticator,
    StudioIdentityResult,
    StudioRuntimeSettings,
    build_default_studio_runtime_settings,
    load_studio_identity_store,
    make_browser_user_password_verifier,
)
from sc_neurocore.studio.platform.auth_throttle import THROTTLED_BROWSER_LOGIN_REASON

UTC = timezone.utc


def _write_identity_file(path: Path) -> tuple[str, str]:
    """Write a real Studio identity store with one admin service account and one browser admin."""
    service_token = "svc-admin-token-for-throttle-test"
    browser_password = "StrongAdminPassword!2026"
    verifier = make_browser_user_password_verifier(browser_password)
    payload = {
        "schema_version": "sc-neurocore.studio.identity.v1",
        "service_accounts": [
            {
                "principal_id": "svc-admin",
                "roles": ["studio.admin"],
                "token_sha256": hashlib.sha256(service_token.encode("utf-8")).hexdigest(),
                "active": True,
            }
        ],
        "browser_users": [
            {
                "username": "admin",
                "principal_id": "browser-admin",
                "roles": ["studio.admin"],
                "password_pbkdf2_sha256": verifier,
                "active": True,
            }
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return service_token, browser_password


def test_single_client_bucket_flood_cannot_lock_out_other_clients() -> None:
    """One client flooding distinct usernames cannot exhaust buckets for legitimate clients."""
    current = datetime(2026, 11, 27, 3, 0, tzinfo=UTC)
    throttle = StudioBrowserLoginThrottle(
        max_failed_attempts=2,
        failure_window_seconds=300.0,
        cooldown_seconds=60.0,
        clock=lambda: current,
        max_buckets=1024,
    )

    attacker_ip = "203.0.113.9"
    admitted_attacker_keys = 0
    denied_attacker_keys = 0
    for idx in range(200):
        with throttle.attempt(f"nonexistent-{idx}", client_id=attacker_ip) as decision:
            if decision.allowed:
                admitted_attacker_keys += 1
                throttle.record_failure(f"nonexistent-{idx}", client_id=attacker_ip)
            else:
                denied_attacker_keys += 1

    assert admitted_attacker_keys <= 64
    assert denied_attacker_keys > 0

    # Legitimate admin from a different client IP must still be admitted cleanly
    with throttle.attempt("admin", client_id="10.0.0.5") as legit:
        assert legit.allowed
    with throttle.attempt("operator", client_id="10.0.0.6") as other_legit:
        assert other_legit.allowed

    snap = throttle.snapshot()
    assert snap.active_bucket_count <= 64


def test_per_client_bucket_cap_validation_and_reclamation() -> None:
    """Invalid per-client quotas are rejected and cleared/expired client buckets are reclaimed."""
    with pytest.raises(ValueError, match="per-client"):
        StudioBrowserLoginThrottle(
            max_failed_attempts=2,
            failure_window_seconds=300.0,
            cooldown_seconds=60.0,
            max_buckets=16,
            max_buckets_per_client=0,
        )

    current = datetime(2026, 11, 27, 3, 0, tzinfo=UTC)
    throttle = StudioBrowserLoginThrottle(
        max_failed_attempts=2,
        failure_window_seconds=10.0,
        cooldown_seconds=60.0,
        clock=lambda: current,
        max_buckets=16,
        max_buckets_per_client=2,
    )

    assert throttle.record_failure("u1", client_id="198.51.100.1").allowed
    assert throttle.record_failure("u2", client_id="198.51.100.1").allowed
    with throttle.attempt("u3", client_id="198.51.100.1") as capped:
        assert not capped.allowed
        assert capped.reason == THROTTLED_BROWSER_LOGIN_REASON
    # Another client is completely unaffected
    with throttle.attempt("u3", client_id="198.51.100.2") as unaffected:
        assert unaffected.allowed

    # Once the first client's failures expire, its quota recovers
    current += timedelta(seconds=11)
    with throttle.attempt("u3", client_id="198.51.100.1") as recovered:
        assert recovered.allowed


def test_http_login_single_ip_flood_does_not_lock_out_legitimate_admin(tmp_path: Path) -> None:
    """A single-client login spray hits 429 locally without blocking another client's admin login."""
    identity_path = tmp_path / "identities.json"
    audit_path = tmp_path / "audit.jsonl"
    _, browser_password = _write_identity_file(identity_path)
    app = create_app(
        runtime_settings=StudioRuntimeSettings(
            allowed_hosts=("127.0.0.1", "testserver"),
            allow_header_principal=False,
            audit_log_path=str(audit_path),
            enforce_route_policies=True,
            identity_file_path=str(identity_path),
            browser_login_max_buckets=8,
            browser_login_max_buckets_per_client=2,
        )
    )
    attacker_client = TestClient(
        app,
        base_url="http://127.0.0.1",
        client=("203.0.113.55", 50000),
        headers={"sec-fetch-site": "none"},
    )
    admin_client = TestClient(
        app,
        base_url="http://127.0.0.1",
        client=("10.10.0.2", 50001),
        headers={"sec-fetch-site": "none"},
    )

    # Two distinct fake usernames fill attacker's per-client quota (2), third returns 429
    r1 = attacker_client.post(
        "/api/studio/auth/login", json={"username": "fake1", "password": "bad"}
    )
    r2 = attacker_client.post(
        "/api/studio/auth/login", json={"username": "fake2", "password": "bad"}
    )
    r3 = attacker_client.post(
        "/api/studio/auth/login", json={"username": "fake3", "password": "bad"}
    )
    assert r1.status_code == 401
    assert r2.status_code == 401
    assert r3.status_code == 429

    # Legitimate admin from distinct IP still logs in cleanly with HTTP 200
    ok = admin_client.post(
        "/api/studio/auth/login",
        json={"username": "admin", "password": browser_password},
    )
    assert ok.status_code == 200
    body: dict[str, Any] = ok.json()
    assert body["principal_id"] == "browser-admin"
    assert isinstance(body["access_token"], str) and body["access_token"]


def test_login_pbkdf2_does_not_hold_identity_runtime_guard(tmp_path: Path) -> None:
    """Password verification runs without holding the identity mutation lock."""
    identity_path = tmp_path / "identities.json"
    audit_path = tmp_path / "audit.jsonl"
    service_token, browser_password = _write_identity_file(identity_path)
    app = create_app(
        runtime_settings=StudioRuntimeSettings(
            allowed_hosts=("127.0.0.1", "testserver"),
            allow_header_principal=False,
            audit_log_path=str(audit_path),
            enforce_route_policies=True,
            identity_file_path=str(identity_path),
        )
    )
    guard = app.state.studio_identity_runtime_guard
    assert isinstance(guard, type(threading.RLock()))

    # Hold the identity runtime guard from another thread only briefly? No: start a slow login
    # in one thread while acquiring the guard (non-blocking) repeatedly from the main thread to
    # confirm PBKDF2 executes outside identity_runtime_guard.
    started = threading.Event()
    finished = threading.Event()
    login_status: list[int] = []

    def do_login() -> None:
        client = TestClient(
            app,
            base_url="http://127.0.0.1",
            client=("10.10.0.8", 50002),
            headers={"sec-fetch-site": "none"},
        )
        started.set()
        resp = client.post(
            "/api/studio/auth/login",
            json={"username": "admin", "password": browser_password},
        )
        login_status.append(resp.status_code)
        finished.set()

    worker = threading.Thread(target=do_login)
    worker.start()
    assert started.wait(timeout=2.0)

    # Probe the lock while PBKDF2 is actively running (~150-400ms); it must remain acquirable
    acquired_during_login = 0
    deadline = time.monotonic() + 5.0
    while not finished.is_set() and time.monotonic() < deadline:
        if guard.acquire(blocking=False):
            acquired_during_login += 1
            guard.release()
        time.sleep(0.005)
    worker.join(timeout=5.0)

    assert login_status == [200]
    assert acquired_during_login >= 3

    # Service account admin route also remains responsive
    admin_client = TestClient(
        app,
        headers={"authorization": f"Bearer {service_token}"},
    )
    listed = admin_client.get("/api/studio/identity/browser-users")
    assert listed.status_code == 200


def test_settings_env_parsing_for_per_client_bucket_cap() -> None:
    """Environment parsing validates positive bounded per-client login bucket caps."""
    parsed = build_default_studio_runtime_settings(
        {
            "SC_NEUROCORE_STUDIO_BROWSER_LOGIN_MAX_BUCKETS": "32",
            "SC_NEUROCORE_STUDIO_BROWSER_LOGIN_MAX_BUCKETS_PER_CLIENT": "8",
        }
    )
    assert parsed.browser_login_max_buckets == 32
    assert parsed.browser_login_max_buckets_per_client == 8

    with pytest.raises(ValueError, match="per-client bucket cap must be an integer"):
        build_default_studio_runtime_settings(
            {"SC_NEUROCORE_STUDIO_BROWSER_LOGIN_MAX_BUCKETS_PER_CLIENT": "abc"}
        )

    with pytest.raises(ValueError, match="per-client bucket cap must be positive"):
        StudioRuntimeSettings(browser_login_max_buckets=16, browser_login_max_buckets_per_client=0)

    with pytest.raises(ValueError, match="must not exceed"):
        StudioRuntimeSettings(browser_login_max_buckets=16, browser_login_max_buckets_per_client=32)

    with pytest.raises(ValueError, match="must not exceed"):
        StudioBrowserLoginThrottle(
            max_failed_attempts=2,
            failure_window_seconds=300.0,
            cooldown_seconds=60.0,
            max_buckets=8,
            max_buckets_per_client=16,
        )


class _RotatingAuthenticator(StudioIdentityAuthenticator):
    """Authenticator subclass invoking a hook inside authenticate_browser_user."""

    def __init__(
        self,
        store: Any,
        *,
        on_authenticate: Callable[[], None],
    ) -> None:
        super().__init__(store)
        self._on_authenticate = on_authenticate

    def authenticate_browser_user(self, username: str, password: str) -> StudioIdentityResult:
        result = super().authenticate_browser_user(username, password)
        self._on_authenticate()
        return result


def _build_toctou_studio_app(
    tmp_path: Path,
) -> tuple[FastAPI, StudioApiContext, Path, Path, str]:
    """Build a real Studio FastAPI app exposing its StudioApiContext for rotation witnesses."""
    identity_path = tmp_path / "identities.json"
    audit_path = tmp_path / "audit" / "studio.jsonl"
    _, browser_password = _write_identity_file(identity_path)
    settings = StudioRuntimeSettings(
        allowed_hosts=("127.0.0.1", "testserver"),
        allow_header_principal=False,
        audit_log_path=str(audit_path),
        enforce_route_policies=True,
        identity_file_path=str(identity_path),
    )
    application = FastAPI(title="SC-NeuroCore Studio", version="1.0.0")
    context = build_studio_api_context(application, settings)
    install_studio_security_middleware(application, context)
    for router in build_studio_routers(context):
        application.include_router(router)
    return application, context, identity_path, audit_path, browser_password


def _write_custom_identity_file(
    path: Path,
    *,
    principal_id: str,
    password: str,
    active: bool = True,
) -> None:
    """Write a Studio identity store for one browser admin with configurable state."""
    payload = {
        "schema_version": "sc-neurocore.studio.identity.v1",
        "service_accounts": [],
        "browser_users": [
            {
                "username": "admin",
                "principal_id": principal_id,
                "roles": ["studio.admin"],
                "password_pbkdf2_sha256": make_browser_user_password_verifier(password),
                "active": active,
            }
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_login_rechecks_after_single_concurrent_store_rotation_and_records_success(
    tmp_path: Path,
) -> None:
    """Single concurrent identity-store rotation re-verifies against the new store and issues once."""
    application, context, identity_path, audit_path, browser_password = _build_toctou_studio_app(
        tmp_path
    )
    client = TestClient(
        application,
        base_url="http://127.0.0.1",
        client=("10.30.0.1", 52001),
        headers={"sec-fetch-site": "none"},
    )

    # Seed one failed login so we prove the post-rotation re-check calls record_success().
    bad = client.post(
        "/api/studio/auth/login",
        json={"username": "admin", "password": "wrong-password"},
    )
    assert bad.status_code == 401
    assert context.studio_browser_login_throttle.snapshot().active_bucket_count == 1

    rotated_path = tmp_path / "identities_v2.json"
    _write_custom_identity_file(
        rotated_path,
        principal_id="browser-admin-rotated",
        password=browser_password,
        active=True,
    )
    store_v1 = load_studio_identity_store(identity_path)
    auth_v2 = StudioIdentityAuthenticator(load_studio_identity_store(rotated_path))

    def _rotate_once() -> None:
        context.studio_identity_authenticator = auth_v2

    context.studio_identity_authenticator = _RotatingAuthenticator(
        store_v1,
        on_authenticate=_rotate_once,
    )

    response = client.post(
        "/api/studio/auth/login",
        json={"username": "admin", "password": browser_password},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["principal_id"] == "browser-admin-rotated"
    assert context.studio_browser_login_throttle.snapshot().active_bucket_count == 0

    session = client.get(
        "/api/studio/auth/session",
        headers={"authorization": f"Bearer {body['access_token']}"},
    )
    assert session.status_code == 200
    assert session.json()["principal_id"] == "browser-admin-rotated"
    assert context.studio_browser_session_manager.revoke_principal("browser-admin-rotated") == 1

    audit_rows = [
        json.loads(line)
        for line in audit_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert any(
        row.get("action") == "studio.auth.login"
        and row.get("decision") == "allow"
        and row.get("principal_id") == "browser-admin-rotated"
        for row in audit_rows
    )


def test_login_denies_401_when_rotated_store_revokes_or_changes_credentials(
    tmp_path: Path,
) -> None:
    """Rotation to a store that disabled the user rejects the login with 401 and no session."""
    application, context, identity_path, audit_path, browser_password = _build_toctou_studio_app(
        tmp_path
    )
    disabled_path = tmp_path / "identities_disabled.json"
    _write_custom_identity_file(
        disabled_path,
        principal_id="browser-admin",
        password=browser_password,
        active=False,
    )
    store_v1 = load_studio_identity_store(identity_path)
    auth_disabled = StudioIdentityAuthenticator(load_studio_identity_store(disabled_path))

    context.studio_identity_authenticator = _RotatingAuthenticator(
        store_v1,
        on_authenticate=lambda: setattr(context, "studio_identity_authenticator", auth_disabled),
    )

    client = TestClient(
        application,
        base_url="http://127.0.0.1",
        client=("10.30.0.2", 52002),
        headers={"sec-fetch-site": "none"},
    )
    response = client.post(
        "/api/studio/auth/login",
        json={"username": "admin", "password": browser_password},
    )
    assert response.status_code == 401
    assert response.json()["detail"] == "invalid_browser_login"
    assert context.studio_browser_session_manager.revoke_principal("browser-admin") == 0

    audit_rows = [
        json.loads(line)
        for line in audit_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert any(
        row.get("action") == "studio.auth.login"
        and row.get("decision") == "deny"
        and row.get("reason") == "invalid_browser_login"
        for row in audit_rows
    )


def test_login_denies_401_with_audit_when_identity_store_rotates_twice(
    tmp_path: Path,
) -> None:
    """Two concurrent identity-store rotations during login fail closed with 401 and deny audit."""
    application, context, identity_path, audit_path, browser_password = _build_toctou_studio_app(
        tmp_path
    )
    store_v1 = load_studio_identity_store(identity_path)
    store_v2 = load_studio_identity_store(identity_path)
    auth_v3 = StudioIdentityAuthenticator(load_studio_identity_store(identity_path))
    auth_v2 = _RotatingAuthenticator(
        store_v2,
        on_authenticate=lambda: setattr(context, "studio_identity_authenticator", auth_v3),
    )
    context.studio_identity_authenticator = _RotatingAuthenticator(
        store_v1,
        on_authenticate=lambda: setattr(context, "studio_identity_authenticator", auth_v2),
    )

    client = TestClient(
        application,
        base_url="http://127.0.0.1",
        client=("10.30.0.3", 52003),
        headers={"sec-fetch-site": "none"},
    )
    response = client.post(
        "/api/studio/auth/login",
        json={"username": "admin", "password": browser_password},
    )
    assert response.status_code == 401
    assert response.json()["detail"] == "invalid_browser_login"
    assert context.studio_browser_session_manager.revoke_principal("browser-admin") == 0

    audit_rows = [
        json.loads(line)
        for line in audit_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert any(
        row.get("action") == "studio.auth.login"
        and row.get("decision") == "deny"
        and row.get("reason") == "invalid_browser_login"
        for row in audit_rows
    )


def test_login_returns_409_when_identity_store_removed_during_verification(
    tmp_path: Path,
) -> None:
    """Removing the identity store while PBKDF2 runs returns 409 identity_store_unavailable."""
    application, context, identity_path, _, browser_password = _build_toctou_studio_app(tmp_path)
    store_v1 = load_studio_identity_store(identity_path)
    context.studio_identity_authenticator = _RotatingAuthenticator(
        store_v1,
        on_authenticate=lambda: setattr(context, "studio_identity_authenticator", None),
    )

    client = TestClient(
        application,
        base_url="http://127.0.0.1",
        client=("10.30.0.4", 52004),
        headers={"sec-fetch-site": "none"},
    )
    response = client.post(
        "/api/studio/auth/login",
        json={"username": "admin", "password": browser_password},
    )
    assert response.status_code == 409
    assert response.json()["detail"] == "identity_store_unavailable"
    assert context.studio_browser_session_manager.revoke_principal("browser-admin") == 0
