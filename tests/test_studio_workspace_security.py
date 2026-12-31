# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio workspace path confinement, lock bounds, and owner ACL tests

"""Verify workspace name confinement, restore token validation, lock bounds, and owner ACLs.

Tests exercise the real FastAPI Studio application, real policy gateway, real
SQLite workspace locks, and real filesystem directories without test doubles.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest


from starlette.testclient import TestClient

from sc_neurocore.studio import project as project_module
from sc_neurocore.studio import workspace_lock as lock_module
from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform import StudioRuntimeSettings
from sc_neurocore.studio.workspace_lock import LOCK_DIR, entry_path, lock_path, workspace_lock
from sc_neurocore.studio.workspace_store import TRASH_DIR, WorkspaceStore
from sc_neurocore.studio.project_paths import PROJECT_ROOT_ENV

STATE = {
    "experiment": {"name": "SCLapicqueLIFNeuron", "dt": 0.1},
    "graph": {"populations": []},
    "hardware_profile": {"target": "ice40"},
}


def _policy_client(tmp_path: Path) -> tuple[Path, TestClient]:
    """Create a policy-enforced Studio client with isolated project root and 3 principals."""
    identities = tmp_path / "identities.json"
    identities.write_text(
        json.dumps(
            {
                "schema_version": "sc-neurocore.studio.identity.v1",
                "service_accounts": [
                    {
                        "principal_id": "alice",
                        "roles": ["studio.viewer"],
                        "token_sha256": hashlib.sha256(b"alice-secret").hexdigest(),
                    },
                    {
                        "principal_id": "bob",
                        "roles": ["studio.viewer"],
                        "token_sha256": hashlib.sha256(b"bob-secret").hexdigest(),
                    },
                    {
                        "principal_id": "admin-op",
                        "roles": ["studio.admin", "studio.viewer"],
                        "token_sha256": hashlib.sha256(b"admin-secret").hexdigest(),
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    projects_dir = tmp_path / "projects"
    projects_dir.mkdir(parents=True, exist_ok=True)
    settings = StudioRuntimeSettings(
        job_root_path=str(tmp_path / "jobs"),
        enforce_route_policies=True,
        identity_file_path=str(identities),
        allow_header_principal=False,
    )
    app = create_app(settings)
    client = TestClient(app, base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"})
    return projects_dir, client


def _auth(token: str) -> dict[str, str]:
    """Return bearer authentication headers."""
    return {"authorization": f"Bearer {token}"}


@pytest.mark.parametrize(
    "bad_name",
    [
        ".locks",
        ".trash",
        ".hidden",
        ".git",
        ".",
        "..",
        "a/b",
        "a\\b",
        "proj\x00x",
        "proj\nx",
        "C:proj",
    ],
    ids=[
        "locks-dir",
        "trash-dir",
        "dot-hidden",
        "dot-git",
        "dot",
        "dotdot",
        "slash",
        "backslash",
        "nul",
        "newline",
        "drive-colon",
    ],
)
def test_reserved_dot_names_and_control_chars_refused_in_name_and_lock(
    tmp_path: Path, bad_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Leading-dot names (including .locks and .trash) and control chars are refused.

    The public save refuses the name before it writes anything under the
    configured project root, and the lock path refuses it too.
    """
    projects = tmp_path / "projects"
    monkeypatch.setenv(PROJECT_ROOT_ENV, str(projects))
    with pytest.raises(ValueError, match="^Invalid project name$"):
        project_module.save_project(bad_name, {"note": "refused"})
    assert not projects.exists() or list(projects.iterdir()) == []
    with pytest.raises(ValueError):
        lock_path(tmp_path, bad_name)


@pytest.mark.parametrize("bad_name", ["", ".", "..", "../out", "/out", "a/b", "a/../../out"])
def test_a_name_that_leaves_the_folder_gives_no_path(tmp_path: Path, bad_name: str) -> None:
    """A name that nobody checked before still cannot name anything but a direct entry."""
    root = tmp_path / "projects"
    store = WorkspaceStore(root=root)
    with pytest.raises(ValueError, match="^Invalid workspace name$"):
        entry_path(root, bad_name)
    with pytest.raises(ValueError, match="^Invalid workspace name$"):
        store.workspace_dir(bad_name)
    assert list(root.iterdir()) == []
    assert not (tmp_path / "out").exists()


def test_a_path_names_the_link_and_not_its_target(tmp_path: Path) -> None:
    """The checks for links need the link: its target must not take its place."""
    root = tmp_path / "projects"
    store = WorkspaceStore(root=root)
    (tmp_path / "outside").mkdir()
    (root / "linked").symlink_to(tmp_path / "outside")
    assert store.workspace_dir("linked") == root / "linked"
    assert store.workspace_dir("linked").is_symlink()
    assert entry_path(root, "Študovňa ..") == root / "Študovňa .."


def test_delete_locks_or_trash_cannot_destroy_workspace_locking(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DELETE /api/project/.locks and .trash are refused and never move internal directories."""
    projects_dir, client = _policy_client(tmp_path)
    monkeypatch.setenv(PROJECT_ROOT_ENV, str(projects_dir))
    saved = client.post(
        "/api/project/save",
        json={"name": "real_proj", "state": STATE},
        headers=_auth("alice-secret"),
    )
    assert saved.status_code == 200
    assert (projects_dir / LOCK_DIR).is_dir()

    del_locks = client.delete("/api/project/.locks", headers=_auth("admin-secret"))
    assert del_locks.status_code == 422
    assert (projects_dir / LOCK_DIR).is_dir()

    del_trash = client.delete("/api/project/.trash", headers=_auth("admin-secret"))
    assert del_trash.status_code == 422

    save_locks = client.post(
        "/api/project/save",
        json={"name": ".locks", "state": STATE},
        headers=_auth("admin-secret"),
    )
    assert save_locks.status_code == 422


@pytest.mark.parametrize(
    "hostile_token",
    [
        "../.locks",
        "../../etc",
        "/etc",
        "a/b",
        "a\\b",
        ".hidden.1-abcd",
        "tok\x00x",
        "C:tok",
    ],
)
def test_restore_refuses_traversal_tokens_with_422_and_preserves_locks(
    tmp_path: Path, hostile_token: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Hostile restore tokens are refused with HTTP 422 without probing outside .trash."""
    projects_dir, client = _policy_client(tmp_path)
    monkeypatch.setenv(PROJECT_ROOT_ENV, str(projects_dir))
    (projects_dir / LOCK_DIR).mkdir(parents=True, exist_ok=True)
    resp = client.post(
        "/api/project/restore",
        json={"token": hostile_token},
        headers=_auth("admin-secret"),
    )
    assert resp.status_code == 422
    assert (projects_dir / LOCK_DIR).is_dir()


def test_restore_refuses_symlink_planted_inside_trash(tmp_path: Path) -> None:
    """A symlink inside .trash pointing outside is refused and never moved."""
    root = tmp_path / "projects"
    outside = tmp_path / "outside_dir"
    outside.mkdir()
    (outside / "marker.txt").write_text("keep", encoding="utf-8")

    store = WorkspaceStore(root=root)
    trash = root / TRASH_DIR
    trash.mkdir(parents=True, exist_ok=True)
    link = trash / "escape.1700000000000-0123456789abcdef0123456789abcdef"
    link.symlink_to(outside)

    with pytest.raises(KeyError):
        store.restore(link.name)
    assert outside.is_dir()
    assert not (root / "escape").exists()


def test_missing_workspace_operations_create_zero_lock_files_and_registry_evicts(
    tmp_path: Path,
) -> None:
    """Probing random nonexistent names creates no .lock.sqlite3 files and leaks no registry RAM."""
    root = tmp_path / "projects"
    store = WorkspaceStore(root=root)

    for idx in range(25):
        missing = f"nonexistent_probe_{idx}"
        with pytest.raises(KeyError):
            store.delete(missing)
        with pytest.raises(KeyError):
            store.load(missing)
        assert store.revisions(missing) == ()
        assert store.exists(missing) is False

    locks_dir = root / LOCK_DIR
    created_locks = list(locks_dir.glob("*.lock.sqlite3")) if locks_dir.exists() else []
    assert created_locks == []
    assert len(lock_module._REGISTRY) == 0

    # Real lock acquisitions must also evict cleanly from _REGISTRY once released
    for idx in range(10):
        with workspace_lock(root, f"real_ws_{idx}"):
            assert len(lock_module._REGISTRY) >= 1
    assert len(lock_module._REGISTRY) == 0


def test_project_routes_enforce_owner_or_admin_acls_across_full_lifecycle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-admin principals cannot list, read, comment, fork, overwrite, delete, or restore others' projects."""
    projects_dir, client = _policy_client(tmp_path)
    monkeypatch.setenv(PROJECT_ROOT_ENV, str(projects_dir))
    # Alice creates alice_proj (rev 1 & rev 2); Bob creates bob_proj
    r1 = client.post(
        "/api/project/save",
        json={"name": "alice_proj", "state": {**STATE, "owner_note": "a1"}},
        headers=_auth("alice-secret"),
    )
    assert r1.status_code == 200
    r2 = client.post(
        "/api/project/save",
        json={
            "name": "alice_proj",
            "state": {**STATE, "owner_note": "a2"},
            "expected_revision": 1,
        },
        headers=_auth("alice-secret"),
    )
    assert r2.status_code == 200
    assert (
        client.post(
            "/api/project/alice_proj/revisions/1/comments",
            json={"body": "Alice private note."},
            headers=_auth("alice-secret"),
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/api/project/save",
            json={"name": "bob_proj", "state": {**STATE, "owner_note": "b1"}},
            headers=_auth("bob-secret"),
        ).status_code
        == 200
    )

    # Listing is actor-scoped for non-admins and complete for admin
    bob_list = client.get("/api/project/list", headers=_auth("bob-secret"))
    assert bob_list.status_code == 200
    assert [p["name"] for p in bob_list.json()] == ["bob_proj"]

    alice_list = client.get("/api/project/list", headers=_auth("alice-secret"))
    assert alice_list.status_code == 200
    assert [p["name"] for p in alice_list.json()] == ["alice_proj"]

    admin_list = client.get("/api/project/list", headers=_auth("admin-secret"))
    assert admin_list.status_code == 200
    assert {p["name"] for p in admin_list.json()} == {"alice_proj", "bob_proj"}

    # Bob is blocked across every single project endpoint for alice_proj
    assert (
        client.get("/api/project/load/alice_proj", headers=_auth("bob-secret")).status_code == 404
    )
    assert (
        client.get("/api/project/alice_proj/revisions", headers=_auth("bob-secret")).status_code
        == 404
    )
    assert (
        client.get("/api/project/alice_proj/comments", headers=_auth("bob-secret")).status_code
        == 404
    )
    assert (
        client.post(
            "/api/project/alice_proj/revisions/1/comments",
            json={"body": "Unauthorized comment"},
            headers=_auth("bob-secret"),
        ).status_code
        == 404
    )
    assert (
        client.post(
            "/api/project/alice_proj/fork",
            json={"new_name": "stolen_fork"},
            headers=_auth("bob-secret"),
        ).status_code
        == 404
    )
    assert (
        client.post(
            "/api/project/alice_proj/branch-refused-edit",
            json={"state": STATE, "base_revision": 1},
            headers=_auth("bob-secret"),
        ).status_code
        == 404
    )
    assert (
        client.get("/api/project/alice_proj/export", headers=_auth("bob-secret")).status_code == 404
    )
    assert client.delete("/api/project/alice_proj", headers=_auth("bob-secret")).status_code == 404
    # Save attempt by Bob on Alice's existing name must not overwrite or leak revision count
    bob_save = client.post(
        "/api/project/save",
        json={"name": "alice_proj", "state": {"hijack": True}, "expected_revision": 2},
        headers=_auth("bob-secret"),
    )
    assert bob_save.status_code == 403
    assert "actual_revision" not in bob_save.text

    # Alice deletes alice_proj -> Bob cannot see or restore it from trash
    del_alice = client.delete("/api/project/alice_proj", headers=_auth("alice-secret"))
    assert del_alice.status_code == 200
    token = del_alice.json()["token"]

    assert client.get("/api/project/deleted", headers=_auth("bob-secret")).json()["deleted"] == []
    assert (
        client.post(
            "/api/project/restore", json={"token": token}, headers=_auth("bob-secret")
        ).status_code
        == 404
    )

    # Admin sees it in trash and can restore it, preserving Alice's ownership
    admin_del = client.get("/api/project/deleted", headers=_auth("admin-secret")).json()["deleted"]
    assert any(entry["token"] == token for entry in admin_del)
    restored = client.post(
        "/api/project/restore", json={"token": token}, headers=_auth("admin-secret")
    )
    assert restored.status_code == 200
    assert (
        client.get("/api/project/load/alice_proj", headers=_auth("alice-secret")).status_code == 200
    )
    assert (
        client.get("/api/project/load/alice_proj", headers=_auth("bob-secret")).status_code == 404
    )

    # Cross-user collisions on fork, branch, import, and restore refuse with 403 (no revision leak)
    bob_fork_collide = client.post(
        "/api/project/bob_proj/fork",
        json={"new_name": "alice_proj"},
        headers=_auth("bob-secret"),
    )
    assert bob_fork_collide.status_code == 403
    assert "actual_revision" not in bob_fork_collide.text

    bob_branch_ok = client.post(
        "/api/project/bob_proj/branch-refused-edit",
        json={"state": STATE, "base_revision": 1, "branch_name": "bob_branch"},
        headers=_auth("bob-secret"),
    )
    assert bob_branch_ok.status_code == 200
    bob_branch_collide = client.post(
        "/api/project/bob_proj/branch-refused-edit",
        json={"state": STATE, "base_revision": 1, "branch_name": "alice_proj"},
        headers=_auth("bob-secret"),
    )
    assert bob_branch_collide.status_code == 403

    bob_export = client.get("/api/project/bob_proj/export", headers=_auth("bob-secret"))
    assert bob_export.status_code == 200
    bob_import_collide = client.post(
        "/api/project/import",
        json={"name": "alice_proj", "document": bob_export.json()},
        headers=_auth("bob-secret"),
    )
    assert bob_import_collide.status_code == 403

    # Restore collision against another principal's live workspace must refuse with 403 (not 409)
    alice_shared = client.post(
        "/api/project/save",
        json={"name": "shared_name", "state": STATE},
        headers=_auth("alice-secret"),
    )
    assert alice_shared.status_code == 200
    shared_del = client.delete("/api/project/shared_name", headers=_auth("alice-secret"))
    assert shared_del.status_code == 200
    shared_token = shared_del.json()["token"]
    assert (
        client.post(
            "/api/project/save",
            json={"name": "shared_name", "state": {**STATE, "owner": "bob"}},
            headers=_auth("bob-secret"),
        ).status_code
        == 200
    )
    restore_collide = client.post(
        "/api/project/restore",
        json={"token": shared_token},
        headers=_auth("alice-secret"),
    )
    assert restore_collide.status_code == 403
    assert "actual_revision" not in restore_collide.text

    # Non-admin probing missing workspaces gets uniform 404 and creates zero lock files
    assert (
        client.get(
            "/api/project/never_existed_xyz/revisions", headers=_auth("bob-secret")
        ).status_code
        == 404
    )
    assert (
        client.get(
            "/api/project/never_existed_xyz/comments", headers=_auth("bob-secret")
        ).status_code
        == 404
    )
    assert (
        client.post(
            "/api/project/never_existed_xyz/revisions/1/comments",
            json={"body": "Probe"},
            headers=_auth("bob-secret"),
        ).status_code
        == 404
    )
    assert not (projects_dir / LOCK_DIR / "never_existed_xyz.lock.sqlite3").exists()


def test_store_defends_against_symlinks_corrupt_heads_and_hidden_files(tmp_path: Path) -> None:
    """Store skips hidden legacy files, symlinks, empty dirs, and corrupt head metadata safely."""
    root = tmp_path / "projects"
    store = WorkspaceStore(root=root)

    # Nonexistent probes leave zero lock files
    assert store.head_revision("absent_ws") is None
    assert store.owner_allowed("absent_ws", actor="alice", is_admin=False) is False
    assert store.deleted(actor="alice", is_admin=False) == ()

    # Empty workspace dir (no head.json) and hidden legacy json
    (root / "empty_dir").mkdir()
    (root / ".hidden_legacy.json").write_text('{"state": {}}', encoding="utf-8")
    assert store.owner_allowed("empty_dir", actor="alice", is_admin=False) is False
    with pytest.raises(KeyError):
        store.revisions("empty_dir", actor="alice", is_admin=False)
    assert store.revisions("empty_dir") == ()
    assert store.list_workspaces() == ()

    # Symlink workspace directory cannot be deleted through the store
    outside = tmp_path / "outside_target"
    outside.mkdir()
    (root / "sym_ws").symlink_to(outside)
    with pytest.raises(KeyError):
        store.delete("sym_ws")
    assert outside.is_dir()

    # Corrupt head.json falls back cleanly to local owner (not accessible to non-admin)
    store.save("corrupt_ws", STATE, expected_revision=None, owner="alice")
    (root / "corrupt_ws" / "head.json").write_text("{corrupt", encoding="utf-8")
    assert store.owner_allowed("corrupt_ws", actor="alice", is_admin=False) is False
    # An actor named "local" owns nothing: the fallback owner belongs to no principal.
    assert store.owner_allowed("corrupt_ws", actor="local", is_admin=False) is False
    assert store.owner_allowed("corrupt_ws", actor="alice", is_admin=True) is True

    # Trash entries with symlinks, missing head, or corrupt head are safely filtered
    trash = root / TRASH_DIR
    trash.mkdir(parents=True, exist_ok=True)
    (trash / "sym_trash.1-aaaa").symlink_to(outside)
    no_head = trash / "nohead.2-bbbb"
    no_head.mkdir()
    bad_head = trash / "badhead.3-cccc"
    bad_head.mkdir()
    (bad_head / "head.json").write_text("{not-json", encoding="utf-8")

    alice_trash = store.deleted(actor="alice", is_admin=False)
    assert alice_trash == ()
    admin_trash = store.deleted(actor="admin", is_admin=True)
    assert {entry["name"] for entry in admin_trash} == {"nohead", "badhead"}
