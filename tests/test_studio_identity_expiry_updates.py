# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — the expiry of an account when an administrator changes it
"""An update of an account changes its expiry only when the request names it."""

from __future__ import annotations

from pathlib import Path

import pytest
from starlette.testclient import TestClient

from sc_neurocore.studio.platform import (
    update_studio_browser_user_record,
    update_studio_identity_record,
)
from tests.studio_identity_admin_support import _admin_headers, _client, _write_identity_file

_VIEWER = "/api/studio/identity/service-accounts/svc-viewer"
_OPERATOR = "/api/studio/identity/browser-users/operator"
_LATER = "2099-01-01T00:00:00Z"
_OVER = "2020-01-01T00:00:00Z"


class _Administrator:
    """Requests of the administrator to a Studio with a service account and a browser user."""

    def __init__(self, folder: Path) -> None:
        store = folder / "studio-identities.json"
        self._headers = _admin_headers(_write_identity_file(store))
        self.studio: TestClient = _client(store, folder / "studio-audit.jsonl")

    def update(self, account: str, **fields: object) -> object:
        """Change an account and return the expiry the answer reports."""
        body = {"active": True, "roles": ["studio.viewer"], **fields}
        answer = self.studio.patch(account, headers=self._headers, json=body)
        assert answer.status_code == 200, answer.text
        return answer.json()["expires_at_utc"]

    def expiry(self, account: str) -> object:
        """Return the stored expiry of an account."""
        return self.studio.get(account, headers=self._headers).json()["expires_at_utc"]


@pytest.fixture
def administrator(tmp_path: Path) -> _Administrator:
    """Return an administrator of a Studio of its own."""
    return _Administrator(tmp_path)


@pytest.mark.parametrize("account", [_VIEWER, _OPERATOR])
def test_an_update_without_an_expiry_keeps_the_stored_one(
    administrator: _Administrator, account: str
) -> None:
    """A change of the roles does not make a temporary account permanent."""
    assert administrator.update(account, expires_at_utc=_LATER) == _LATER
    assert administrator.update(account, roles=["studio.admin"]) == _LATER
    assert administrator.expiry(account) == _LATER
    assert administrator.update(account, expires_at_utc=None) is None
    assert administrator.update(account) is None
    assert administrator.expiry(account) is None


def test_a_service_account_that_is_over_stays_shut_after_an_update(
    administrator: _Administrator,
) -> None:
    """The token of an expired account opens nothing until the expiry is taken away."""
    read = {"authorization": "Bearer viewer-token"}
    administrator.update(_VIEWER, expires_at_utc=_OVER)
    administrator.update(_VIEWER, roles=["studio.admin"])
    refused = administrator.studio.get(_VIEWER, headers=read)
    assert (refused.status_code, refused.json()["detail"]) == (401, "expired_identity_token")
    administrator.update(_VIEWER, roles=["studio.admin"], expires_at_utc=None)
    assert administrator.studio.get(_VIEWER, headers=read).status_code == 200


def test_a_browser_user_that_is_over_stays_shut_after_an_update(
    administrator: _Administrator,
) -> None:
    """An expired user cannot sign in after a change of the roles."""
    login = {"username": "operator", "password": "operator-password"}
    administrator.update(_OPERATOR, expires_at_utc=_OVER)
    administrator.update(_OPERATOR)
    assert administrator.studio.post("/api/studio/auth/login", json=login).status_code == 401
    administrator.update(_OPERATOR, expires_at_utc=None)
    assert administrator.studio.post("/api/studio/auth/login", json=login).status_code == 200


def test_the_functions_of_the_store_keep_an_expiry_that_is_left_out(tmp_path: Path) -> None:
    """A caller in Python who names no expiry means the same as a request without the field."""
    store = tmp_path / "studio-identities.json"
    _write_identity_file(store)
    for expiry in (_LATER, None):
        update_studio_identity_record(
            store,
            principal_id="svc-viewer",
            roles=["studio.viewer"],
            active=True,
            expires_at_utc=expiry,
        )
        update_studio_browser_user_record(
            store, username="operator", roles=["studio.viewer"], active=True, expires_at_utc=expiry
        )
        account = update_studio_identity_record(
            store, principal_id="svc-viewer", roles=["studio.admin"], active=True
        )
        user = update_studio_browser_user_record(
            store, username="operator", roles=["studio.admin"], active=True
        )
        assert (account.expires_at_utc, user.expires_at_utc) == (expiry, expiry)
        assert account.roles == user.roles == ("studio.admin",)
