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
import secrets
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from httpx2 import Response
import pytest
from starlette.testclient import TestClient

from sc_neurocore.studio.api import build_studio_routers
from sc_neurocore.studio.api.runtime import StudioApiContext, build_studio_api_context
from sc_neurocore.studio.api.security import install_studio_security_middleware
from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform import (
    Principal,
    StudioBrowserLoginThrottle,
    StudioBrowserSessionManager,
    StudioIdentityAuthenticator,
    StudioRuntimeSettings,
    build_default_studio_runtime_settings,
    load_studio_identity_store,
    make_browser_user_password_verifier,
)
from sc_neurocore.studio.platform.auth_throttle import THROTTLED_BROWSER_LOGIN_REASON
from sc_neurocore.studio.setting_limits import (
    DEFAULT_STUDIO_BROWSER_MAX_SESSIONS,
    DEFAULT_STUDIO_BROWSER_MAX_SESSIONS_PER_PRINCIPAL,
)
from tests.studio_identity_admin_support import _admin_headers
from tools.host_limits import time_limit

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
    assert started.wait(timeout=time_limit(2))

    # Probe the lock while PBKDF2 is actively running (~150-400ms); it must remain acquirable
    acquired_during_login = 0
    deadline = time.monotonic() + time_limit(5)
    while not finished.is_set() and time.monotonic() < deadline:
        if guard.acquire(blocking=False):
            acquired_during_login += 1
            guard.release()
        time.sleep(0.005)
    worker.join(timeout=time_limit(5))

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


@dataclass(frozen=True)
class _RotationApp:
    """A Studio with an expiring browser administrator and a separate service administrator."""

    identity_path: Path
    context: StudioApiContext
    audit_path: Path
    login: TestClient
    admin: TestClient
    password: str


def _rotation_app(
    tmp_path: Path,
    *,
    total: int = DEFAULT_STUDIO_BROWSER_MAX_SESSIONS,
    personal: int = DEFAULT_STUDIO_BROWSER_MAX_SESSIONS_PER_PRINCIPAL,
    token_factory: Callable[[], str] | None = None,
) -> _RotationApp:
    """Give the browser administrator a real expiry that verification must check."""
    identity_path = tmp_path / "identities.json"
    audit_path = tmp_path / "audit" / "studio.jsonl"
    service_token, password = _write_identity_file(identity_path)
    payload = json.loads(identity_path.read_text(encoding="utf-8"))
    expiry = datetime.now(UTC) + timedelta(days=1)
    payload["browser_users"][0]["expires_at_utc"] = expiry.isoformat()
    payload["browser_users"].append(
        {
            "username": "colleague",
            "principal_id": "browser-colleague",
            "roles": ["studio.admin"],
            "password_pbkdf2_sha256": make_browser_user_password_verifier(
                "SecondUserPassword!2026"
            ),
            "active": True,
        }
    )
    identity_path.write_text(json.dumps(payload), encoding="utf-8")
    settings = StudioRuntimeSettings(
        browser_max_sessions=total,
        browser_max_sessions_per_principal=personal,
        allowed_hosts=("127.0.0.1", "testserver"),
        allow_header_principal=False,
        audit_log_path=str(audit_path),
        enforce_route_policies=True,
        identity_file_path=str(identity_path),
    )
    application = FastAPI(title="SC-NeuroCore Studio", version="1.0.0")
    context = build_studio_api_context(application, settings)
    if token_factory is not None:
        context.studio_browser_session_manager = StudioBrowserSessionManager(
            ttl_seconds=settings.browser_session_ttl_seconds,
            token_factory=token_factory,
            max_sessions=total,
            max_sessions_per_principal=personal,
        )
        application.state.studio_browser_session_manager = context.studio_browser_session_manager
    install_studio_security_middleware(application, context)
    for router in build_studio_routers(context):
        application.include_router(router)
    return _RotationApp(
        identity_path=identity_path,
        context=context,
        audit_path=audit_path,
        login=TestClient(
            application,
            base_url="http://127.0.0.1",
            client=("10.30.0.1", 52001),
            headers={"sec-fetch-site": "none"},
        ),
        admin=TestClient(
            application,
            base_url="http://127.0.0.1",
            client=("10.30.0.9", 52009),
            headers={"sec-fetch-site": "none", **_admin_headers(service_token)},
        ),
        password=password,
    )


def _login_while(app: _RotationApp, *rotations: Callable[[], None]) -> Response:
    """Finish a store change during each requested verification, in order.

    The expiring administrator consults the clock after password verification.
    At this point another thread can finish a real update before the login
    continues. Give the new store the same clock only if another change is
    due. The clock always returns the current UTC time.
    """
    context = app.context
    assert context.studio_browser_login_throttle.snapshot().active_bucket_count == 0
    rendezvous = threading.Barrier(2, timeout=time_limit(120))

    def expiry_time() -> datetime:
        """Rendezvous with the writer before reading the wall clock."""
        rendezvous.wait()
        rendezvous.wait()
        return datetime.now(UTC)

    def prepare_read() -> StudioIdentityAuthenticator:
        """Use the published identity records with a synchronised expiry check."""
        authenticator = StudioIdentityAuthenticator(
            load_studio_identity_store(app.identity_path), clock=expiry_time
        )
        with context.app.state.studio_identity_runtime_guard:
            context.studio_identity_authenticator = authenticator
            context.app.state.studio_identity_authenticator = authenticator
        return authenticator

    current = prepare_read()
    with ThreadPoolExecutor(max_workers=1) as worker:
        pending = worker.submit(
            app.login.post,
            "/api/studio/auth/login",
            json={"username": "admin", "password": app.password},
        )
        try:
            for number, rotate in enumerate(rotations, 1):
                rendezvous.wait()
                rotate()
                assert context.studio_identity_authenticator is not current
                assert not pending.done()
                if number < len(rotations):
                    current = prepare_read()
                rendezvous.wait()
            return pending.result(timeout=time_limit(120))
        finally:
            rendezvous.abort()


def _create_user(app: _RotationApp, username: str) -> None:
    """Rotate the store by creating another browser user through the administration route."""
    created = app.admin.post(
        "/api/studio/identity/browser-users",
        json={
            "username": username,
            "principal_id": f"browser-{username}",
            "roles": ["studio.admin"],
            "password": "AnotherStrongPassword!2026",
        },
    )
    assert created.status_code == 200, created.text


def _deny_rows(audit_path: Path) -> list[dict[str, Any]]:
    """Return the login denials the audit log recorded."""
    return [
        row
        for line in audit_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
        and (row := json.loads(line)).get("action") == "studio.auth.login"
        and row.get("decision") == "deny"
    ]


def test_account_change_cannot_overtake_session_issuance(tmp_path: Path) -> None:
    """A change to a verified account must still revoke the session being issued."""
    issuing = threading.Barrier(2, timeout=time_limit(120))

    def issue_token() -> str:
        """Produce a real token once the writer has tried to enter the critical section."""
        issuing.wait()
        issuing.wait()
        return secrets.token_urlsafe(32)

    app = _rotation_app(tmp_path, token_factory=issue_token)
    guard: threading.RLock = app.context.app.state.studio_identity_runtime_guard

    def writer_can_enter() -> bool:
        """Check from the writer thread without waiting for a change of scheduling."""
        if guard.acquire(blocking=False):
            guard.release()
            return True
        return False

    assert writer_can_enter()
    with ThreadPoolExecutor(max_workers=1) as worker:
        login = worker.submit(
            app.login.post,
            "/api/studio/auth/login",
            json={"username": "admin", "password": app.password},
        )
        try:
            issuing.wait()
            assert not writer_can_enter()
            issuing.wait()
            changed = app.admin.patch(
                "/api/studio/identity/browser-users/admin",
                json={"roles": ["studio.admin"], "active": False},
            )
            signed_in = login.result(timeout=time_limit(120))
        finally:
            issuing.abort()

    assert signed_in.status_code == 200
    assert changed.status_code == 200
    assert changed.json()["active"] is False
    assert writer_can_enter()
    session = app.login.get(
        "/api/studio/auth/session", headers=_admin_headers(signed_in.json()["access_token"])
    )
    assert session.status_code == 401
    assert app.context.studio_browser_session_manager.revoke_principal("browser-admin") == 0


def test_rechecked_sign_in_observes_session_capacity(tmp_path: Path) -> None:
    """A successful recheck still needs a free place and records the refusal once."""
    app = _rotation_app(tmp_path, total=1, personal=1)
    sessions = app.context.studio_browser_session_manager
    sessions.issue(Principal(principal_id="browser-colleague", roles=frozenset({"studio.admin"})))

    def rotate_store() -> None:
        """Publish a new identity store while the original login is being verified."""
        _create_user(app, "rotation-witness")

    response = _login_while(app, rotate_store)
    assert response.status_code == 503
    assert response.json() == {"detail": "browser_session_capacity"}
    assert int(response.headers["Retry-After"]) > 0
    (refusal,) = _deny_rows(app.audit_path)
    assert refusal["reason"] == "browser_session_capacity"
    assert refusal["principal_id"] == "browser-admin"
    assert sessions.revoke_principal("browser-admin") == 0
    assert sessions.revoke_principal("browser-colleague") == 1


def test_login_rechecks_after_a_concurrent_store_rotation_and_records_success(
    tmp_path: Path,
) -> None:
    """A store rotated during verification is checked again, and the success clears the bucket.

    Another administrator creates a user during verification. An incorrect
    password then records a failure for the same key. The original login
    succeeds after a fresh check and clears that failure.
    """
    app = _rotation_app(tmp_path)
    throttle = app.context.studio_browser_login_throttle
    intruder = TestClient(
        app.login.app,
        base_url="http://127.0.0.1",
        client=("10.30.0.1", 52001),
        headers={"sec-fetch-site": "none"},
    )

    def rotate_then_fail_once() -> None:
        """Rotate the store, then record one failed login for the same key."""
        _create_user(app, "rotation-witness")
        failed = intruder.post(
            "/api/studio/auth/login", json={"username": "admin", "password": "wrong-password"}
        )
        assert failed.status_code == 401
        assert throttle.snapshot().active_bucket_count == 1

    response = _login_while(app, rotate_then_fail_once)

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["principal_id"] == "browser-admin"
    assert throttle.snapshot().active_bucket_count == 0
    session = app.login.get(
        "/api/studio/auth/session", headers=_admin_headers(body["access_token"])
    )
    assert session.status_code == 200
    assert session.json()["principal_id"] == "browser-admin"


@pytest.mark.parametrize("change", ["deactivated", "password_rotated"])
def test_login_denies_401_when_a_concurrent_rotation_revokes_the_credentials(
    tmp_path: Path, change: str
) -> None:
    """A store rotated during verification to disable the user, or change the password, denies.

    The rotation is a real request of another administrator; the login,
    checked again against the rotated store, issues no session and is
    audited as a denial.
    """
    app = _rotation_app(tmp_path)

    def revoke() -> None:
        """Disable the administrator, or give the administrator a new password."""
        if change == "deactivated":
            changed = app.admin.request(
                "PATCH",
                "/api/studio/identity/browser-users/admin",
                json={"roles": ["studio.admin"], "active": False},
            )
        else:
            changed = app.admin.post(
                "/api/studio/identity/browser-users/admin/password",
                json={"password": "ReplacementPassword!2026"},
            )
        assert changed.status_code == 200, changed.text

    response = _login_while(app, revoke)

    assert response.status_code == 401
    assert response.json()["detail"] == "invalid_browser_login"
    assert app.context.studio_browser_session_manager.revoke_principal("browser-admin") == 0
    assert [row["reason"] for row in _deny_rows(app.audit_path)] == ["invalid_browser_login"]


def test_login_denies_401_with_audit_when_the_store_rotates_during_both_verifications(
    tmp_path: Path,
) -> None:
    """An unchanged account stays valid, yet two successive store updates prevent issuance."""
    app = _rotation_app(tmp_path)

    def update() -> None:
        """Publish the same permissions for the other account through Studio."""
        updated = app.admin.request(
            "PATCH",
            "/api/studio/identity/browser-users/colleague",
            json={"roles": ["studio.admin"], "active": True},
        )
        assert updated.status_code == 200, updated.text

    response = _login_while(app, update, update)
    assert response.status_code == 401
    assert response.json()["detail"] == "invalid_browser_login"
    assert app.context.studio_browser_session_manager.revoke_principal("browser-admin") == 0
    decisions = [
        (row["action"], row["decision"])
        for line in app.audit_path.read_text(encoding="utf-8").splitlines()
        if (row := json.loads(line))["action"]
        in {"studio.identity.browser_user.update", "studio.auth.login"}
    ]
    assert decisions == [
        ("studio.identity.browser_user.update", "allow"),
        ("studio.identity.browser_user.update", "allow"),
        ("studio.auth.login", "deny"),
    ]
    assert [row["reason"] for row in _deny_rows(app.audit_path)] == ["invalid_browser_login"]


def test_login_returns_409_when_identity_store_removed_during_verification(
    tmp_path: Path,
) -> None:
    """Withdrawing the identity store before verification finishes prevents issuance."""
    app = _rotation_app(tmp_path)
    context = app.context

    def withdraw_store() -> None:
        """Withdraw the running service's store under its writer lock."""
        with context.app.state.studio_identity_runtime_guard:
            context.studio_identity_authenticator = None
            context.app.state.studio_identity_authenticator = None

    response = _login_while(app, withdraw_store)
    assert response.status_code == 409
    assert response.json()["detail"] == "identity_store_unavailable"
    assert context.studio_browser_session_manager.revoke_principal("browser-admin") == 0
