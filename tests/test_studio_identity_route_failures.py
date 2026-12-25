# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio identity route failure tests

"""Exercise identity-route failures through the public Studio API, from real states.

Every failure comes from a real state: the audit log path taken by a
directory, so no append can succeed; a one-byte rotation limit with a directory
where the rotated generation goes, so a request's authorisation is recorded and
its own outcome is not; an identity store holding text that is not JSON;
unknown principals; blank roles; and the last active administrator trying to
give the role up. No part of Studio is replaced.

Not reached, by design: ``identity_request_invalid`` for a plain ``ValueError``
from the identity store functions. Every check they make raises an authored
refusal, which the routes return with its own message, and the request schema
refuses a password shorter than twelve characters before the store sees it.
"""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
import stat
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform import (
    JsonlAuditSink,
    StudioRuntimeSettings,
    make_browser_user_password_verifier,
)

_ROLE_REFUSAL = "Studio identity roles must be non-empty strings."
_LAST_ADMIN_REFUSAL = (
    "Studio identity updates must leave at least one active unexpired studio.admin principal."
)


def _write_identity_store(path: Path, line_ends: str = "\n") -> None:
    """Write one valid service account and browser administrator.

    ``line_ends`` are taken in turn, so two different ones make a mixed file.
    """
    lines = json.dumps(
        {
            "browser_users": [
                {
                    "active": True,
                    "expires_at_utc": None,
                    "password_pbkdf2_sha256": make_browser_user_password_verifier(
                        "operator-password"
                    ),
                    "principal_id": "human-operator",
                    "roles": ["studio.admin", "studio.viewer"],
                    "username": "operator",
                }
            ],
            "schema_version": "sc-neurocore.studio.identity.v1",
            "service_accounts": [
                {
                    "active": True,
                    "expires_at_utc": None,
                    "principal_id": "svc-admin",
                    "roles": ["studio.admin", "studio.viewer"],
                    "token_sha256": hashlib.sha256(b"admin-token").hexdigest(),
                }
            ],
        },
        indent=2,
    ).split("\n")
    ends = {"mixed": ["\n", "\r\n"]}.get(line_ends, [line_ends])
    text = "".join(line + ends[index % len(ends)] for index, line in enumerate(lines))
    path.write_bytes(text.encode("utf-8"))


def _configured_client(
    tmp_path: Path,
    *,
    browser_login_max_failures: int = 5,
    audit_rotation_bytes: int | None = None,
    line_ends: str | None = "\n",
) -> TestClient:
    """Return an authenticated client with a valid persistent identity store.

    With ``audit_rotation_bytes`` the audit log rotates once it holds that many
    bytes and keeps one rotated generation. Without ``line_ends`` the client
    starts on the store that an earlier one left.
    """
    identity_path = tmp_path / "studio-identities.json"
    if line_ends is not None:
        _write_identity_store(identity_path, line_ends)
    application = create_app(
        StudioRuntimeSettings(
            audit_log_path=str(tmp_path / "audit" / "studio.jsonl"),
            audit_retained_files=1,
            audit_rotation_bytes=audit_rotation_bytes,
            browser_login_cooldown_seconds=60.0,
            browser_login_failure_window_seconds=300.0,
            browser_login_max_failures=browser_login_max_failures,
            enforce_route_policies=True,
            allow_header_principal=False,
            identity_file_path=str(identity_path),
            job_root_path=str(tmp_path / "jobs"),
        )
    )
    return TestClient(
        application,
        base_url="http://127.0.0.1",
        headers={"Authorization": "Bearer admin-token", "sec-fetch-site": "none"},
    )


def _accounts(client: TestClient) -> list[object]:
    """Return the service accounts and the browser users that an administrator sees."""
    answers = [
        client.get(f"/api/studio/identity/{kind}") for kind in ("service-accounts", "browser-users")
    ]
    assert [answer.status_code for answer in answers] == [200, 200]
    return [answer.json() for answer in answers]


def _unconfigured_client(tmp_path: Path) -> TestClient:
    """Return a client without a persistent identity store."""
    application = create_app(
        StudioRuntimeSettings(
            audit_log_path=str(tmp_path / "audit" / "studio.jsonl"),
            enforce_route_policies=False,
            identity_file_path=None,
            job_root_path=str(tmp_path / "jobs"),
        )
    )
    return TestClient(application, base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"})


def _block_rotation(tmp_path: Path) -> Path:
    """Put a directory where the one rotated audit generation goes.

    With a one-byte rotation limit, the first append of a request (its
    authorisation) goes into the empty log; the second (the route's own
    outcome) must rotate, and rotation cannot drop a directory, so it fails.
    """
    rotated = tmp_path / "audit" / "studio.jsonl.1"
    rotated.mkdir(parents=True)
    return rotated


def _break_audit(tmp_path: Path) -> Path:
    """Put a directory where the audit log lives, so every later append really fails."""
    audit = tmp_path / "audit" / "studio.jsonl"
    if audit.exists():
        audit.unlink()
    audit.mkdir(parents=True)
    return audit


def test_login_requires_an_identity_store(tmp_path: Path) -> None:
    """Browser login fails closed when persistent identities are unavailable."""
    response = _unconfigured_client(tmp_path).post(
        "/api/studio/auth/login",
        json={"username": "operator", "password": "operator-password"},
    )

    assert response.status_code == 409
    assert response.json()["detail"] == "identity_store_unavailable"


@pytest.mark.parametrize(
    ("method", "route", "payload"),
    [
        ("GET", "/api/studio/identity/browser-users", None),
        (
            "POST",
            "/api/studio/identity/browser-users",
            {
                "password": "new-password",
                "principal_id": "human-new",
                "roles": ["studio.viewer"],
                "username": "new-user",
            },
        ),
        ("GET", "/api/studio/identity/browser-users/operator", None),
        ("GET", "/api/studio/identity/service-accounts/svc-admin", None),
        (
            "PATCH",
            "/api/studio/identity/service-accounts/svc-admin",
            {"active": True, "roles": ["studio.admin"]},
        ),
        (
            "PATCH",
            "/api/studio/identity/browser-users/operator",
            {"active": True, "roles": ["studio.admin"]},
        ),
        (
            "POST",
            "/api/studio/identity/browser-users/operator/password",
            {"password": "rotated-password"},
        ),
    ],
)
def test_identity_admin_routes_require_a_store(
    tmp_path: Path,
    method: str,
    route: str,
    payload: dict[str, object] | None,
) -> None:
    """Every identity administration route fails closed without a store."""
    response = _unconfigured_client(tmp_path).request(method, route, json=payload)

    assert response.status_code == 409
    assert response.json()["detail"] == "identity_store_unavailable"


@pytest.mark.parametrize(
    ("route", "expected_detail"),
    [
        (
            "/api/studio/identity/browser-users/missing-user",
            "identity_browser_user_not_found",
        ),
        (
            "/api/studio/identity/service-accounts/missing-service",
            "identity_service_account_not_found",
        ),
    ],
)
def test_identity_record_lookup_returns_stable_not_found(
    tmp_path: Path,
    route: str,
    expected_detail: str,
) -> None:
    """Unknown public record lookups return type-specific errors."""
    response = _configured_client(tmp_path).get(route)

    assert response.status_code == 404
    assert response.json()["detail"] == expected_detail


def test_service_account_lookup_returns_public_record(tmp_path: Path) -> None:
    """A service-account lookup returns its token-free public projection."""
    response = _configured_client(tmp_path).get("/api/studio/identity/service-accounts/svc-admin")

    assert response.status_code == 200
    assert response.json() == {
        "active": True,
        "expires_at_utc": None,
        "principal_id": "svc-admin",
        "roles": ["studio.admin", "studio.viewer"],
    }
    assert "token" not in response.text


@pytest.mark.parametrize(
    ("credentials", "expected_stage"),
    [
        ({"username": "operator", "password": "wrong-password"}, "deny"),
        ({"username": "operator", "password": "operator-password"}, "allow"),
    ],
)
def test_login_audit_failure_fails_closed(
    tmp_path: Path,
    credentials: dict[str, str],
    expected_stage: str,
) -> None:
    """Both denied and successful authentication require durable audit evidence."""
    client = _configured_client(tmp_path)
    audit = _break_audit(tmp_path)

    response = client.post("/api/studio/auth/login", json=credentials)

    assert response.status_code == 503, expected_stage
    assert response.json()["detail"] == "audit_append_failed"
    assert str(audit) not in response.text


def test_throttled_login_audit_failure_fails_closed(tmp_path: Path) -> None:
    """A pre-throttled denial is not returned without its audit record."""
    client = _configured_client(tmp_path, browser_login_max_failures=1)
    priming = client.post(
        "/api/studio/auth/login",
        json={"username": "operator", "password": "wrong-password"},
    )
    assert priming.status_code == 429
    _break_audit(tmp_path)

    response = client.post(
        "/api/studio/auth/login",
        json={"username": "operator", "password": "wrong-password"},
    )

    assert response.status_code == 503
    assert response.json()["detail"] == "audit_append_failed"


def test_logout_audit_failure_fails_closed(tmp_path: Path) -> None:
    """Session revocation requires durable audit evidence after its authorisation."""
    client = _configured_client(tmp_path, audit_rotation_bytes=1)
    _block_rotation(tmp_path)

    response = client.post("/api/studio/auth/logout")

    assert response.status_code == 503
    assert response.json()["detail"] == "audit_append_failed"


@pytest.mark.parametrize(
    "route",
    [
        "/api/studio/identity/service-accounts",
        "/api/studio/identity/browser-users",
        "/api/studio/identity/service-accounts/svc-admin",
        "/api/studio/identity/browser-users/operator",
    ],
)
def test_identity_reads_hide_store_parse_failures(tmp_path: Path, route: str) -> None:
    """A store that is no longer JSON maps to a stable health response without its text."""
    client = _configured_client(tmp_path)
    (tmp_path / "studio-identities.json").write_text("{not json", encoding="utf-8")

    response = client.get(route)

    assert response.status_code == 503
    assert response.json()["detail"] == "identity_store_unhealthy"
    assert "not json" not in response.text


@pytest.mark.parametrize(
    ("method", "route", "payload", "expected_status", "expected_detail"),
    [
        (
            "PATCH",
            "/api/studio/identity/service-accounts/svc-unknown",
            {"active": True, "roles": ["studio.admin"]},
            404,
            "identity_service_account_not_found",
        ),
        (
            "PATCH",
            "/api/studio/identity/service-accounts/svc-admin",
            {"active": True, "roles": ["   "]},
            422,
            _ROLE_REFUSAL,
        ),
        (
            "PATCH",
            "/api/studio/identity/browser-users/nobody",
            {"active": True, "roles": ["studio.admin"]},
            404,
            "identity_browser_user_not_found",
        ),
        (
            "PATCH",
            "/api/studio/identity/browser-users/operator",
            {"active": True, "roles": ["   "]},
            422,
            _ROLE_REFUSAL,
        ),
        (
            "POST",
            "/api/studio/identity/browser-users/nobody/password",
            {"password": "rotated-password"},
            404,
            "identity_browser_user_not_found",
        ),
    ],
)
def test_identity_mutations_refuse_with_their_reasons(
    tmp_path: Path,
    method: str,
    route: str,
    payload: dict[str, object],
    expected_status: int,
    expected_detail: str,
) -> None:
    """Unknown principals and blank roles keep their public answer and change nothing."""
    client = _configured_client(tmp_path)
    before = (tmp_path / "studio-identities.json").read_bytes()

    response = client.request(method, route, json=payload)

    assert response.status_code == expected_status
    assert response.json()["detail"] == expected_detail
    assert (tmp_path / "studio-identities.json").read_bytes() == before


def test_the_last_active_administrator_cannot_give_the_role_up(tmp_path: Path) -> None:
    """Refuse a browser administrator's own demotion once no other administrator is left.

    The service account first gives up its own administrator role, which is
    allowed while the browser operator is still one. The operator, signed in,
    then tries to do the same and is refused with the lifecycle reason.
    """
    client = _configured_client(tmp_path)
    signed_in = client.post(
        "/api/studio/auth/login",
        json={"username": "operator", "password": "operator-password"},
    )
    assert signed_in.status_code == 200
    operator = {"Authorization": f"Bearer {signed_in.json()['access_token']}"}
    stepped_down = client.request(
        "PATCH",
        "/api/studio/identity/service-accounts/svc-admin",
        json={"active": True, "roles": ["studio.viewer"]},
    )
    assert stepped_down.status_code == 200

    response = client.request(
        "PATCH",
        "/api/studio/identity/browser-users/operator",
        headers=operator,
        json={"active": True, "roles": ["studio.viewer"]},
    )

    assert response.status_code == 409
    assert response.json()["detail"] == _LAST_ADMIN_REFUSAL
    kept = client.get("/api/studio/identity/browser-users/operator", headers=operator)
    assert "studio.admin" in kept.json()["roles"]


@pytest.mark.parametrize("line_ends", ["\n", "\r\n", "mixed"], ids=["lf", "crlf", "mixed"])
@pytest.mark.parametrize(
    ("method", "route", "payload"),
    [
        (
            "POST",
            "/api/studio/identity/browser-users",
            {
                "password": "new-password",
                "principal_id": "human-new",
                "roles": ["studio.viewer"],
                "username": "new-user",
            },
        ),
        (
            "PATCH",
            "/api/studio/identity/service-accounts/svc-admin",
            {"active": True, "roles": ["studio.viewer"]},
        ),
        (
            "PATCH",
            "/api/studio/identity/browser-users/operator",
            {"active": True, "roles": ["studio.viewer"]},
        ),
        (
            "POST",
            "/api/studio/identity/browser-users/operator/password",
            {"password": "rotated-password"},
        ),
    ],
)
def test_identity_mutation_audit_failure_fails_closed(
    tmp_path: Path,
    method: str,
    route: str,
    payload: dict[str, object],
    line_ends: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An identity mutation is neither acknowledged nor kept without audit evidence.

    The request's authorisation is recorded; recording its outcome then fails,
    the route answers 503 without the audit location, and the store holds
    exactly what it held before the request, whatever ends its lines. A Studio
    started again reads the former accounts from it, and the same request
    changes the store once its outcome can be recorded.
    """
    untouched = tmp_path / "untouched"
    untouched.mkdir(mode=0o700)
    accounts = _accounts(_configured_client(untouched))
    client = _configured_client(tmp_path, audit_rotation_bytes=1, line_ends=line_ends)
    rotated = _block_rotation(tmp_path)
    store = tmp_path / "studio-identities.json"
    before = store.read_bytes()
    caplog.clear()

    response = client.request(method, route, json=payload)

    assert response.status_code == 503
    assert response.json()["detail"] == "audit_append_failed"
    assert str(rotated.parent) not in response.text
    authorised = (tmp_path / "audit" / "studio.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(authorised) == 1
    assert store.read_bytes() == before
    assert stat.S_IMODE(store.stat().st_mode) == 0o600
    # A reader narrows a wider file with a warning, so the undo wrote a private one.
    assert not [entry for entry in caplog.records if entry.name == "sc_neurocore.studio.identity"]
    rotated.rmdir()
    assert _accounts(client) == accounts
    restarted = _configured_client(tmp_path, line_ends=None)
    assert _accounts(restarted) == accounts
    assert restarted.request(method, route, json=payload).status_code == 200
    assert store.read_bytes() != before


def test_a_password_rotation_that_cannot_be_audited_leaves_the_old_password(
    tmp_path: Path,
) -> None:
    """Keep signing in with the old password after a rotation whose outcome was not recorded.

    Once the audit can be written again, the old password still opens a session
    and the refused replacement does not, so the answer and the store agree.
    """
    client = _configured_client(tmp_path, audit_rotation_bytes=1)
    rotated = _block_rotation(tmp_path)
    refused = client.post(
        "/api/studio/identity/browser-users/operator/password",
        json={"password": "rotated-password"},
    )
    assert refused.status_code == 503
    rotated.rmdir()

    old = client.post(
        "/api/studio/auth/login", json={"username": "operator", "password": "operator-password"}
    )
    new = client.post(
        "/api/studio/auth/login", json={"username": "operator", "password": "rotated-password"}
    )

    assert old.status_code == 200
    assert new.status_code == 401


def test_an_unwritable_audit_log_refuses_a_mutation_before_its_authorisation(
    tmp_path: Path,
) -> None:
    """Refuse at the gateway when not even the authorisation can be recorded."""
    client = _configured_client(tmp_path)
    audit = _break_audit(tmp_path)

    response = client.request(
        "PATCH",
        "/api/studio/identity/service-accounts/svc-admin",
        json={"active": True, "roles": ["studio.admin", "studio.viewer"]},
    )

    assert response.status_code == 503
    assert response.json()["detail"] == "audit_append_failed"
    assert str(audit) not in response.text


def test_a_torn_audit_row_refuses_a_mutation_and_keeps_the_store(tmp_path: Path) -> None:
    """Answer 503, not an internal error, while the last audit row cannot be read."""
    client = _configured_client(tmp_path)
    audit = tmp_path / "audit" / "studio.jsonl"
    audit.parent.mkdir()
    audit.write_text('{"event_hash":"ab', encoding="utf-8")
    store = tmp_path / "studio-identities.json"
    before = store.read_bytes()

    response = client.request(
        "PATCH",
        "/api/studio/identity/service-accounts/svc-admin",
        json={"active": True, "roles": ["studio.admin", "studio.viewer"]},
    )

    assert (response.status_code, response.json()["detail"]) == (503, "audit_append_failed")
    assert store.read_bytes() == before
    assert audit.read_text(encoding="utf-8") == '{"event_hash":"ab'


def test_accounts_changed_beside_other_requests_leave_one_audit_chain(tmp_path: Path) -> None:
    """Answer every request that arrives beside others, and record all of them in one chain."""
    first = _configured_client(tmp_path)

    def requests(number: int) -> list[int]:
        """Change an account in one thread and read it in the others."""
        client = TestClient(first.app, base_url=str(first.base_url), headers=dict(first.headers))
        route = "/api/studio/identity/service-accounts/svc-admin"
        change = {"active": True, "roles": ["studio.admin", "studio.viewer"]}
        if number:
            return [client.get(route).status_code for _ in range(12)]
        return [client.patch(route, json=change).status_code for _ in range(6)]

    with ThreadPoolExecutor(max_workers=6) as threads:
        answers = [code for codes in threads.map(requests, range(6)) for code in codes]

    assert answers == [200] * (6 + 5 * 12)
    status = JsonlAuditSink(tmp_path / "audit" / "studio.jsonl").status()
    assert (status.integrity_verified, status.quarantined_event_count) == (True, 0)
    assert status.retained_event_count is not None
    assert status.retained_event_count >= len(answers)
