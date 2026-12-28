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
import secrets
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI
import httpx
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
from sc_neurocore.studio.platform.identity_passwords import (
    MIN_BROWSER_USER_PASSWORD_ITERATIONS,
    verify_browser_user_password,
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


#: Seconds one login's password verification lasts in the rotation tests.
_VERIFICATION_SECONDS = 2.0


def _costly_verifier(password: str, seconds: float) -> str:
    """Return a real PBKDF2 verifier whose cost takes about ``seconds`` on this machine.

    The verifier uses Studio's documented encoding; Studio's own verifier
    accepts it, which the caller checks.
    """
    salt = secrets.token_hex(16)
    began = time.monotonic()
    hashlib.pbkdf2_hmac("sha256", b"calibration", bytes.fromhex(salt), 200_000)
    per_iteration = (time.monotonic() - began) / 200_000
    iterations = max(MIN_BROWSER_USER_PASSWORD_ITERATIONS, int(seconds / per_iteration))
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), bytes.fromhex(salt), iterations
    ).hex()
    return f"pbkdf2_sha256${iterations}${salt}${digest}"


@dataclass(frozen=True)
class _RotationApp:
    """A real Studio app whose every login verifies for a known, long time."""

    context: StudioApiContext
    audit_path: Path
    login: TestClient
    admin: TestClient
    password: str


@pytest.fixture(scope="module")
def costly() -> str:
    """Make one costly verifier for the module, checked by Studio's own verifier."""
    verifier = _costly_verifier("CostlyUserPassword!2026", _VERIFICATION_SECONDS)
    assert verify_browser_user_password("CostlyUserPassword!2026", verifier)
    return verifier


def _rotation_app(tmp_path: Path, costly: str) -> _RotationApp:
    """Build a real Studio app whose identity store makes each login verify for seconds.

    The store holds a service administrator, the browser administrator who
    logs in, and a second browser user whose verifier was made at a high
    cost. Studio verifies every login to the store's highest cost, so each
    login of the administrator takes as long as that verifier.
    """
    identity_path = tmp_path / "identities.json"
    audit_path = tmp_path / "audit" / "studio.jsonl"
    service_token, password = _write_identity_file(identity_path)
    payload = json.loads(identity_path.read_text(encoding="utf-8"))
    payload["browser_users"].append(
        {
            "username": "costly",
            "principal_id": "browser-costly",
            "roles": ["studio.admin"],
            "password_pbkdf2_sha256": costly,
            "active": True,
        }
    )
    identity_path.write_text(json.dumps(payload), encoding="utf-8")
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
    return _RotationApp(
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


def _login_while(
    app: _RotationApp, password: str, *rotations: tuple[float, Callable[[], None]]
) -> tuple[httpx.Response, float, list[float]]:
    """Log the administrator in and run each rotation at its delay after verification began.

    Verification has begun once the login holds its throttle reservation,
    which the throttle's public snapshot counts. Each rotation is a real
    request to Studio's identity administration routes. Returns the
    response, the seconds from the start of verification to the response,
    and the seconds at which each rotation had returned.
    """
    throttle = app.context.studio_browser_login_throttle
    assert throttle.snapshot().active_bucket_count == 0
    answer: dict[str, Any] = {}

    def login() -> None:
        """Send the login and note when it returned."""
        answer["response"] = app.login.post(
            "/api/studio/auth/login", json={"username": "admin", "password": password}
        )
        answer["returned"] = time.monotonic()

    thread = threading.Thread(target=login)
    thread.start()
    deadline = time.monotonic() + time_limit(30)
    while throttle.snapshot().active_bucket_count == 0:
        assert time.monotonic() < deadline, "the login never reached verification"
        time.sleep(0.005)
    began = time.monotonic()
    finished = []
    for delay, rotate in rotations:
        time.sleep(max(0.0, began + delay - time.monotonic()))
        rotate()
        finished.append(time.monotonic() - began)
    thread.join(timeout=time_limit(120))
    assert not thread.is_alive()
    return answer["response"], answer["returned"] - began, finished


def _touch_costly_user(app: _RotationApp) -> None:
    """Rotate the store cheaply: an administrator rewrites the costly user's unchanged metadata."""
    updated = app.admin.request(
        "PATCH",
        "/api/studio/identity/browser-users/costly",
        json={"roles": ["studio.admin"], "active": True},
    )
    assert updated.status_code == 200, updated.text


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


def test_login_rechecks_after_a_concurrent_store_rotation_and_records_success(
    tmp_path: Path, costly: str
) -> None:
    """A store rotated during verification is checked again, and the success clears the bucket.

    While the administrator's login verifies, another administrator creates
    a user, which rotates the store; a failed login for the same key is
    recorded meanwhile. The login verifies again against the rotated store,
    so it takes two verifications, then succeeds and clears that failure.
    """
    app = _rotation_app(tmp_path, costly)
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

    response, elapsed, finished = _login_while(app, app.password, (0.0, rotate_then_fail_once))

    assert finished[0] < elapsed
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
    tmp_path: Path, costly: str, change: str
) -> None:
    """A store rotated during verification to disable the user, or change the password, denies.

    The rotation is a real request of another administrator; the login,
    checked again against the rotated store, issues no session and is
    audited as a denial.
    """
    app = _rotation_app(tmp_path, costly)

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

    response, elapsed, finished = _login_while(app, app.password, (0.0, revoke))

    assert finished[0] < elapsed
    assert response.status_code == 401
    assert response.json()["detail"] == "invalid_browser_login"
    assert app.context.studio_browser_session_manager.revoke_principal("browser-admin") == 0
    assert [row["reason"] for row in _deny_rows(app.audit_path)] == ["invalid_browser_login"]


def test_login_denies_401_with_audit_when_the_store_rotates_during_both_verifications(
    tmp_path: Path, costly: str
) -> None:
    """A store that rotates again while the login re-verifies fails closed.

    The first rotation lands during the first verification and the second
    halfway through the re-verification. Each rewrites the costly user's
    unchanged metadata, which needs no password hashing, and the
    administrator stays valid in every store, so only the second rotation
    can deny the login. Password hashing speed varies with the machine's
    load, so a calibration login with one rotation times the two
    verifications first; an attempt whose second rotation landed outside the
    re-verification succeeds instead and is timed again, at most three times.
    """
    app = _rotation_app(tmp_path, costly)
    calibration, two_verifications, _finished = _login_while(
        app, app.password, (0.0, lambda: _touch_costly_user(app))
    )
    assert calibration.status_code == 200, calibration.text
    attempts: list[tuple[int, float, list[float]]] = []
    for _attempt in range(3):
        response, two_verifications, finished = _login_while(
            app,
            app.password,
            (0.0, lambda: _touch_costly_user(app)),
            (0.75 * two_verifications, lambda: _touch_costly_user(app)),
        )
        attempts.append((response.status_code, two_verifications, finished))
        if response.status_code == 401:
            break
        assert response.status_code == 200, response.text

    assert response.status_code == 401, attempts
    assert finished[-1] < two_verifications
    assert response.json()["detail"] == "invalid_browser_login"
    successes = 1 + sum(status == 200 for status, _seconds, _moments in attempts)
    assert app.context.studio_browser_session_manager.revoke_principal("browser-admin") == successes
    assert [row["reason"] for row in _deny_rows(app.audit_path)] == ["invalid_browser_login"]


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
