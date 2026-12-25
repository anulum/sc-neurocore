# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Workspaces without an owner belong to no principal

"""A workspace that names no owner is reachable only by an administrator.

The security reading of 2026-12-02 (authenticated upgrade and rollback) asks that
ownership never be inferred and that the fallback owner never collide with a principal.
Studio records such a workspace as owned by ``local``; these tests hold that no
principal, ``local`` included, reaches it without the admin role, and that no identity
can take that id.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sc_neurocore.studio.api.security import _studio_principal_from_headers
from sc_neurocore.studio.platform.bootstrap import bootstrap_studio_admin_identity
from sc_neurocore.studio.platform.identity import (
    StudioIdentityAuthenticator,
    add_studio_browser_user_record,
    load_studio_identity_store,
)
from sc_neurocore.studio.platform.identity_refusals import StudioIdentityRefused
from sc_neurocore.studio.workspace_store import (
    UNOWNED_OWNER,
    WorkspaceAccessDenied,
    WorkspaceNameTaken,
    WorkspaceStore,
)
from tests.studio_identity_admin_support import _write_identity_file

STATE = {"note": "saved before owner ACLs"}


def _store(tmp_path: Path) -> WorkspaceStore:
    """Hold one unowned workspace, as a release without owner ACLs saved it.

    Parameters
    ----------
    tmp_path : pathlib.Path
        The test's directory.

    Returns
    -------
    WorkspaceStore
        A store whose workspace ``legacy`` has no owner of its own.
    """
    store = WorkspaceStore(root=tmp_path / "workspaces", clock=lambda: 1.0)
    store.save("legacy", STATE, expected_revision=None, owner=UNOWNED_OWNER)
    return store


@pytest.mark.parametrize("actor", ["local", "LOCAL", "alice"])
def test_no_principal_owns_an_unowned_workspace(tmp_path: Path, actor: str) -> None:
    """Without the admin role, no actor, not even one named local, reaches it.

    Parameters
    ----------
    tmp_path : pathlib.Path
        The test's directory.
    actor : str
        The acting principal.
    """
    store = _store(tmp_path)
    assert store.owner_allowed("legacy", actor=actor, is_admin=False) is False


def test_an_administrator_and_internal_calls_still_reach_it(tmp_path: Path) -> None:
    """The admin role and calls that name no actor keep their access."""
    store = _store(tmp_path)
    assert store.owner_allowed("legacy", actor="alice", is_admin=True) is True
    assert store.owner_allowed("legacy", actor=None, is_admin=False) is True


def test_an_unowned_trash_entry_is_not_restored_by_a_principal_named_local(
    tmp_path: Path,
) -> None:
    """Restore from trash follows the same rule; an administrator restores it."""
    store = _store(tmp_path)
    token = store.delete("legacy").name
    for actor in ("local", "alice"):
        with pytest.raises(KeyError):
            store.restore(token, actor=actor, is_admin=False)
    assert store.restore(token, actor="admin", is_admin=True) == "legacy"


def test_an_old_file_is_not_hidden_by_the_restore_of_a_principal(tmp_path: Path) -> None:
    """A name that an unopened file from before revisions has is in use for everyone."""
    store = _store(tmp_path)
    store.save("shared", {"note": "deleted"}, owner="alice", actor="alice", is_admin=False)
    token = store.delete("shared", actor="alice", is_admin=False).name
    document = {"name": "shared", "saved_at": 1.0, "version": "0.3.0", "state": {"note": "old"}}
    (store.root / "shared.json").write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(WorkspaceAccessDenied):
        store.restore(token, actor="alice", is_admin=False)
    with pytest.raises(WorkspaceNameTaken):
        store.restore(token, actor="admin", is_admin=True)

    assert store.load("shared")["state"] == {"note": "old"}
    assert [entry["token"] for entry in store.deleted(actor="alice", is_admin=False)] == [token]


@pytest.mark.parametrize("principal_id", ["local", "Local", " LOCAL "])
def test_a_browser_user_cannot_take_the_reserved_id(tmp_path: Path, principal_id: str) -> None:
    """Identity creation refuses the id that names unowned workspaces.

    Parameters
    ----------
    tmp_path : pathlib.Path
        The test's directory.
    principal_id : str
        A spelling of the reserved id.
    """
    identity_path = tmp_path / "studio-identities.json"
    _write_identity_file(identity_path)
    with pytest.raises(StudioIdentityRefused, match="reserved"):
        add_studio_browser_user_record(
            identity_path,
            password="operator-password",
            principal_id=principal_id,
            roles=["studio.viewer"],
            username="newcomer",
        )


def test_the_bootstrap_admin_cannot_take_the_reserved_id(tmp_path: Path) -> None:
    """The first-deployment admin identity refuses the reserved id as well."""
    with pytest.raises(ValueError, match="reserved"):
        bootstrap_studio_admin_identity(tmp_path / "identity.json", principal_id="local")


@pytest.mark.parametrize("value", ["local", "LOCAL", " local "])
def test_a_header_principal_named_local_is_no_principal(value: str) -> None:
    """The development header path reads the reserved id as no principal at all.

    Parameters
    ----------
    value : str
        The header value.
    """
    assert _studio_principal_from_headers({"x-studio-principal": value}) is None
    named = _studio_principal_from_headers({"x-studio-principal": "alice"})
    assert named is not None and named.principal_id == "alice"


def test_an_unowned_trash_entry_is_listed_to_administrators_only(tmp_path: Path) -> None:
    """The trash listing follows the owner rule: no name or token reaches a non-admin."""
    store = _store(tmp_path)
    token = store.delete("legacy").name
    for actor in ("local", "alice"):
        assert store.deleted(actor=actor, is_admin=False) == ()
    assert [entry["token"] for entry in store.deleted(actor="admin", is_admin=True)] == [token]


def test_an_identity_written_before_the_reservation_does_not_authenticate(tmp_path: Path) -> None:
    """A service account or browser user whose file already says ``local`` gets no principal."""
    identity_path = tmp_path / "studio-identities.json"
    token = _write_identity_file(identity_path)
    document = json.loads(identity_path.read_text(encoding="utf-8"))
    document["service_accounts"][0]["principal_id"] = "local"
    document["browser_users"][0]["principal_id"] = "Local"
    identity_path.write_text(json.dumps(document), encoding="utf-8")
    authenticator = StudioIdentityAuthenticator(load_studio_identity_store(identity_path))
    by_token = authenticator.authenticate_authorization_header(f"Bearer {token}")
    assert (by_token.principal, by_token.failure_reason) == (None, "reserved_identity_principal")
    by_password = authenticator.authenticate_browser_user("operator", "operator-password")
    assert (by_password.principal, by_password.failure_reason) == (None, "invalid_browser_login")
