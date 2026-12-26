# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Workspace request refusals and recovery over HTTP

"""Prove workspace request validation leaves the real store recoverable."""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
from fastapi import FastAPI
from starlette.testclient import TestClient

from sc_neurocore.studio.api.design import build_design_router
from sc_neurocore.studio.api.runtime import build_studio_api_context
from sc_neurocore.studio.api.security import install_studio_security_middleware
from sc_neurocore.studio.platform import (
    RoutePolicy,
    RoutePolicyRegistry,
    RouteVisibility,
    StudioRuntimeSettings,
)
from sc_neurocore.studio.workspace_lock import LOCK_DIR
from tests.test_studio_workspace_routes import STATE, _save
from tests.test_studio_workspace_routes import client as client


@pytest.mark.parametrize(
    ("name", "detail"), [("", "Project name required"), ("  ", "Invalid project name")]
)
def test_refused_name_creates_no_workspace(client: TestClient, name: str, detail: str) -> None:
    """Refuse an absent or whitespace-only name before creating any project."""
    assert _save(client, "existing", STATE, None)["revision"] == 1

    response = client.post("/api/project/save", json={"name": name, "state": STATE})

    assert response.status_code == 422
    assert response.json() == {"detail": detail}
    projects = client.get("/api/project/list")
    assert projects.status_code == 200
    assert [entry["name"] for entry in projects.json()] == ["existing"]
    assert client.get("/api/project/load/existing").json()["state"] == STATE


LONGEST = ["n" * 128, "ž" * 117, "名" * 78, "😀" * 58 + "nn"]


@pytest.mark.parametrize("name", LONGEST)
@pytest.mark.parametrize("old", [False, True])
def test_the_longest_name_works_in_every_operation(
    client: TestClient, tmp_path: Path, name: str, old: bool
) -> None:
    """Save, delete, restore and fork a project whose files take the longest names there are."""
    if old:
        document = {"name": name, "saved_at": 1.0, "version": "0.3.0", "state": STATE}
        (tmp_path / "projects").mkdir()
        (tmp_path / "projects" / f"{name}.json").write_text(json.dumps(document), encoding="utf-8")
    else:
        assert _save(client, name, STATE, None)["revision"] == 1
    deleted = client.delete(f"/api/project/{name}")
    assert deleted.status_code == 200, deleted.text
    restored = client.post("/api/project/restore", json={"token": deleted.json()["token"]})
    assert restored.status_code == 200, restored.text
    assert client.get(f"/api/project/load/{name}").json()["state"] == STATE
    assert client.post(f"/api/project/{name}/fork", json={"new_name": "copy"}).status_code == 200


@pytest.mark.parametrize(
    ("name", "kept"),
    [
        ("n" * 128, "n" * 110),
        ("n" * 109 + " end", "n" * 109),
        ("名" * 78, "名" * 72),
        ("n" * 110, "n" * 110),
    ],
)
def test_a_branch_of_a_long_name_needs_no_name_of_its_own(
    client: TestClient, name: str, kept: str
) -> None:
    """The refused edit is kept under a name that fits and says what it diverged from."""
    _save(client, name, STATE, None)
    response = client.post(
        f"/api/project/{name}/branch-refused-edit",
        json={"base_revision": 1, "state": {"note": "refused"}},
    )
    assert response.status_code == 200, response.text
    assert response.json()["branched"] == f"{kept} (from revision 1)"
    stored = client.get(f"/api/project/load/{kept} (from revision 1)")
    assert stored.json()["state"] == {"note": "refused"}


@pytest.mark.parametrize("name", ["n" * 129, "ž" * 117 + "n", "名" * 78 + "n", "😀" * 59])
def test_a_longer_name_is_refused_with_its_limits(
    client: TestClient, tmp_path: Path, name: str
) -> None:
    """Say how long a name may be before any file of the project is made."""
    response = client.post("/api/project/save", json={"name": name, "state": STATE})
    assert (response.status_code, response.json()) == (
        422,
        {
            "detail": "The project name is too long: at most 128 characters and 234 bytes. "
            "A letter outside ASCII takes two to four bytes."
        },
    )
    projects = tmp_path / "projects"
    assert not projects.exists() or list(projects.iterdir()) == []


@pytest.mark.parametrize(
    ("request_body", "status", "detail"),
    [
        ({}, 422, "new_name required"),
        (
            {"new_name": "fork", "revision": True},
            422,
            "revision must be an integer revision number",
        ),
        ({"new_name": "fork", "revision": 9}, 404, "Project 'source' not found"),
    ],
)
def test_refused_fork_preserves_source_and_makes_no_copy(
    client: TestClient, request_body: dict[str, object], status: int, detail: str
) -> None:
    """Check the refusal and the unchanged source, then fork a valid revision."""
    state = {**STATE, "review": "accepted"}
    _save(client, "source", state, None)

    response = client.post("/api/project/source/fork", json=request_body)

    assert response.status_code == status
    assert response.json() == {"detail": detail}
    assert client.get("/api/project/load/fork").status_code == 404
    assert client.get("/api/project/load/source").json()["state"] == state
    assert (
        client.post(
            "/api/project/source/fork", json={"new_name": "fork", "revision": 1}
        ).status_code
        == 200
    )
    assert client.get("/api/project/load/fork").json()["state"] == state


def test_restore_without_token_leaves_the_copy_recoverable(client: TestClient) -> None:
    """Keep a deleted workspace intact until its recovery token is supplied."""
    _save(client, "reviewed", STATE, None)
    deleted = client.delete("/api/project/reviewed")
    assert deleted.status_code == 200
    token = deleted.json()["token"]
    assert client.delete("/api/project/reviewed").status_code == 404

    refusal = client.post("/api/project/restore", json={})

    assert refusal.status_code == 422
    assert refusal.json() == {"detail": "token required"}
    assert client.get("/api/project/load/reviewed").status_code == 404
    assert client.post("/api/project/restore", json={"token": token}).status_code == 200
    assert client.get("/api/project/load/reviewed").json()["state"] == STATE


LIVE = {**STATE, "note": "live"}


def _save_live(client: TestClient, root: Path) -> None:
    """Save another project twice under the name of the deleted one."""
    _save(client, "reviewed", LIVE, None)
    _save(client, "reviewed", LIVE, 1)


def _copy_an_old_file(client: TestClient, root: Path) -> None:
    """Bring a project that was saved before revisions existed and not opened since."""
    document = {"name": "reviewed", "saved_at": 1.0, "version": "0.3.0", "state": LIVE}
    (root / "reviewed.json").write_text(json.dumps(document), encoding="utf-8")


def _damage_the_head(client: TestClient, root: Path) -> None:
    """Leave a project whose record of the current revision cannot be read."""
    _save_live(client, root)
    (root / "reviewed" / "head.json").write_text("{", encoding="utf-8")


def _lose_the_head(client: TestClient, root: Path) -> None:
    """Leave the revisions of a project without a record of the current one."""
    _save_live(client, root)
    (root / "reviewed" / "head.json").unlink()


def test_a_project_that_cannot_be_listed_keeps_its_name(client: TestClient, tmp_path: Path) -> None:
    """A deleted project waits as well while a file stands where the live one keeps its revisions."""
    revisions = tmp_path / "projects" / "reviewed" / "revisions"
    _save(client, "reviewed", STATE, None)
    token = client.delete("/api/project/reviewed").json()["token"]
    _save_live(client, tmp_path)
    kept = revisions.rename(tmp_path / "kept")
    revisions.write_text("", encoding="utf-8")

    refusal = client.post("/api/project/restore", json={"token": token})

    assert refusal.status_code == 409
    told = refusal.json()["detail"]
    assert (told["error"], told["actual_revision"]) == ("workspace_name_taken", 0)
    revisions.unlink()
    kept.rename(revisions)
    assert client.get("/api/project/load/reviewed").json()["state"] == LIVE


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no limit of a file's size")
def test_a_first_save_that_the_disk_refused_does_not_hold_the_name(
    client: TestClient, tmp_path: Path
) -> None:
    """A new project under the name of a deleted one could not be written; the old one returns."""
    from tests.resource_limits_support import LOCK_JOURNAL_BYTES, file_size_limit

    revisions = tmp_path / "projects" / "reviewed" / "revisions"
    _save(client, "reviewed", STATE, None)
    token = client.delete("/api/project/reviewed").json()["token"]
    large = {**LIVE, "note": "n" * 2 * LOCK_JOURNAL_BYTES}
    with file_size_limit(LOCK_JOURNAL_BYTES):
        failed = client.post("/api/project/save", json={"name": "reviewed", "state": large})
    assert (failed.status_code, failed.json()) == (500, {"detail": "Internal error"})
    assert list(revisions.iterdir()) == []

    restored = client.post("/api/project/restore", json={"token": token})

    assert restored.status_code == 200, restored.text
    assert client.get("/api/project/load/reviewed").json()["state"] == STATE


@pytest.mark.parametrize("left", ["reviewed", "reviewed/revisions"])
def test_an_empty_directory_does_not_hold_the_name(
    client: TestClient, tmp_path: Path, left: str
) -> None:
    """A save that was killed before it wrote a file, in this or an older release, left one."""
    _save(client, "reviewed", STATE, None)
    token = client.delete("/api/project/reviewed").json()["token"]
    (tmp_path / "projects" / left).mkdir(parents=True)
    assert client.post("/api/project/restore", json={"token": token}).status_code == 200
    assert client.get("/api/project/load/reviewed").json()["state"] == STATE


def _leave_a_note(workspace: Path) -> None:
    """Put a file of the user beside the empty revisions."""
    (workspace / "note.txt").write_text("mine", encoding="utf-8")


def _leave_a_part_of_a_revision(workspace: Path) -> None:
    """Leave the temporary file of a save that was killed while it wrote."""
    (workspace / "revisions" / ".1.json.ab12.tmp").write_text("{", encoding="utf-8")


def _link_the_revisions(workspace: Path) -> None:
    """Let the revisions lie in another, empty folder."""
    (workspace / "revisions").rmdir()
    elsewhere = workspace.parent.parent / "elsewhere"
    elsewhere.mkdir()
    (workspace / "revisions").symlink_to(elsewhere, target_is_directory=True)


@pytest.mark.parametrize("leave", [_leave_a_note, _leave_a_part_of_a_revision, _link_the_revisions])
def test_a_directory_that_holds_anything_keeps_the_name(
    client: TestClient, tmp_path: Path, leave: Callable[[Path], None]
) -> None:
    """Restoring removes nothing but empty directories."""
    workspace = tmp_path / "projects" / "reviewed"
    _save(client, "reviewed", STATE, None)
    token = client.delete("/api/project/reviewed").json()["token"]
    (workspace / "revisions").mkdir(parents=True)
    leave(workspace)
    before = sorted(workspace.rglob("*"))

    refusal = client.post("/api/project/restore", json={"token": token})

    assert (refusal.status_code, refusal.json()["detail"]["error"]) == (409, "workspace_name_taken")
    assert sorted(workspace.rglob("*")) == before
    waiting = client.get("/api/project/deleted").json()["deleted"]
    assert [entry["token"] for entry in waiting] == [token]


def _stored(root: Path) -> dict[str, bytes]:
    """Return every stored file but those of the locks."""
    files = (path.relative_to(root) for path in root.rglob("*") if path.is_file())
    return {str(path): (root / path).read_bytes() for path in files if path.parts[0] != LOCK_DIR}


@pytest.mark.parametrize(
    ("occupy", "revision", "readable"),
    [
        (_save_live, 2, True),
        (_copy_an_old_file, 0, True),
        (_damage_the_head, 2, False),
        (_lose_the_head, 2, False),
    ],
)
def test_a_deleted_project_waits_while_its_name_is_in_use(
    client: TestClient,
    tmp_path: Path,
    occupy: Callable[[TestClient, Path], None],
    revision: int,
    readable: bool,
) -> None:
    """Say that the name is in use, keep both projects, and restore once the name is free."""
    root = tmp_path / "projects"
    _save(client, "reviewed", STATE, None)
    token = client.delete("/api/project/reviewed").json()["token"]
    occupy(client, root)
    before = _stored(root)

    refusal = client.post("/api/project/restore", json={"token": token})

    assert refusal.status_code == 409
    assert refusal.json()["detail"] == {
        "actual_revision": revision,
        "error": "workspace_name_taken",
        "expected_revision": None,
        "reason": (
            "the name of the deleted project is in use. Nothing was changed: the deleted project "
            "stays in the trash, and what has the name stays as it is. To restore the deleted "
            "project, first delete the project that has its name now; that one can be restored "
            "later, too."
        ),
    }
    assert _stored(root) == before
    if readable:
        assert client.get("/api/project/load/reviewed").json()["state"] == LIVE

    other = client.delete("/api/project/reviewed")
    assert other.status_code == 200
    assert client.post("/api/project/restore", json={"token": token}).status_code == 200
    assert client.get("/api/project/load/reviewed").json()["state"] == STATE
    waiting = client.get("/api/project/deleted").json()["deleted"]
    assert [entry["token"] for entry in waiting] == [other.json()["token"]]


def _exported(client: TestClient) -> dict[str, object]:
    """Return the portable document of the project ``source``."""
    document: dict[str, object] = client.get("/api/project/source/export?revision=1").json()
    return document


@pytest.mark.parametrize(
    ("route", "request_body"),
    [
        ("save", lambda client: {"name": "reviewed", "state": STATE}),
        ("save", lambda client: {"name": "reviewed", "state": STATE, "expected_revision": None}),
        ("source/fork", lambda client: {"new_name": "reviewed"}),
        (
            "source/branch-refused-edit",
            lambda client: {"base_revision": 1, "state": STATE, "branch_name": "reviewed"},
        ),
        ("import", lambda client: {"name": "reviewed", "document": _exported(client)}),
    ],
    ids=["save", "save as new", "fork", "branch", "import"],
)
def test_new_work_under_a_name_in_use_is_told_so(
    client: TestClient,
    tmp_path: Path,
    route: str,
    request_body: Callable[[TestClient], dict[str, object]],
) -> None:
    """Name the project that is there, change nothing, and accept the work under a free name."""
    _save(client, "source", STATE, None)
    _save(client, "reviewed", LIVE, None)
    _save(client, "reviewed", LIVE, 1)
    body = request_body(client)
    before = _stored(tmp_path / "projects")

    refusal = client.post(f"/api/project/{route}", json=body)

    assert refusal.status_code == 409
    assert refusal.json()["detail"] == {
        "actual_revision": 2,
        "error": "workspace_conflict",
        "expected_revision": None,
        "reason": (
            "a project with this name exists already, at revision 2. Nothing was changed. Use "
            "another name, or open that project and go on from there."
        ),
    }
    assert _stored(tmp_path / "projects") == before
    (name,) = (key for key, value in body.items() if value == "reviewed")
    accepted = client.post(f"/api/project/{route}", json={**body, name: "free"})
    assert accepted.status_code == 200
    assert client.get("/api/project/load/free").json()["state"] == STATE


def test_a_save_on_a_project_that_is_gone_offers_a_new_one(
    client: TestClient, tmp_path: Path
) -> None:
    """Say that the project is missing, not that somebody moved it to revision 0."""
    _save(client, "reviewed", STATE, None)
    assert client.delete("/api/project/reviewed").status_code == 200
    before = _stored(tmp_path / "projects")
    body = {"name": "reviewed", "state": LIVE}

    refusal = client.post("/api/project/save", json={**body, "expected_revision": 1})

    assert refusal.status_code == 409
    assert refusal.json()["detail"] == {
        "actual_revision": 0,
        "error": "workspace_conflict",
        "expected_revision": 1,
        "reason": (
            "no project has this name, so nothing was saved on its revision 1. Save the work as "
            "a new project."
        ),
    }
    assert _stored(tmp_path / "projects") == before
    assert client.post("/api/project/save", json=body).status_code == 200
    assert client.get("/api/project/load/reviewed").json()["state"] == LIVE


def test_refused_branch_name_leaves_the_edit_available_for_a_named_branch(
    client: TestClient,
) -> None:
    """Keep the accepted revision intact while a refused edit is named and saved."""
    _save(client, "source", STATE, None)
    _save(client, "source", {**STATE, "note": "accepted edit"}, 1)
    unsaved = {**STATE, "note": "independent edit"}
    stale = client.post(
        "/api/project/save", json={"name": "source", "state": unsaved, "expected_revision": 1}
    )
    assert stale.status_code == 409
    assert stale.json()["detail"]["reason"] == (
        "the workspace moved to revision 2 while you were editing revision 1; reload and "
        "reapply your change."
    )

    body = {"base_revision": 1, "state": unsaved}
    refusal = client.post(
        "/api/project/source/branch-refused-edit", json={**body, "branch_name": 5}
    )

    assert refusal.status_code == 422
    assert refusal.json() == {"detail": "branch_name must be a string"}
    assert [entry["name"] for entry in client.get("/api/project/list").json()] == ["source"]
    recovered = client.post(
        "/api/project/source/branch-refused-edit", json={**body, "branch_name": "alternative"}
    )
    assert recovered.status_code == 200
    assert recovered.json()["branched"] == "alternative"
    assert client.get("/api/project/load/alternative").json()["state"] == unsaved
    assert client.get("/api/project/load/source").json()["state"]["note"] == "accepted edit"


def test_transfer_declines_an_absent_revision_and_a_document_of_the_wrong_type(
    client: TestClient,
) -> None:
    """Require a real source revision and portable document before importing."""
    _save(client, "source", STATE, None)
    missing = client.get("/api/project/source/export?revision=9")
    assert missing.status_code == 404
    assert "not found" in missing.json()["detail"]

    refusal = client.post("/api/project/import", json={"name": "fork", "document": []})

    assert refusal.status_code == 422
    assert refusal.json() == {"detail": "name and document required"}
    assert client.get("/api/project/load/fork").status_code == 404
    exported = client.get("/api/project/source/export?revision=1")
    assert exported.status_code == 200
    assert (
        client.post(
            "/api/project/import", json={"name": "fork", "document": exported.json()}
        ).status_code
        == 200
    )
    assert client.get("/api/project/load/fork").json()["state"] == STATE


def test_save_requires_an_actor_when_route_policy_marks_it_public(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Refuse an anonymous save at the workspace boundary despite an open route rule."""
    projects = tmp_path / "projects"
    monkeypatch.setenv("SC_NEUROCORE_STUDIO_PROJECT_ROOT", str(projects))
    app = FastAPI()
    context = build_studio_api_context(
        app,
        StudioRuntimeSettings(enforce_route_policies=True, job_root_path=str(tmp_path / "jobs")),
    )
    context.studio_route_policies = RoutePolicyRegistry()
    context.studio_route_policies.register(
        "POST", "/api/project/save", RoutePolicy(RouteVisibility.PUBLIC)
    )
    install_studio_security_middleware(app, context)
    app.include_router(build_design_router(context))

    payload = {"name": "shared", "state": STATE}
    try:
        with TestClient(
            app, base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}
        ) as http:
            refused = http.post("/api/project/save", json=payload)
            assert refused.status_code == 401, refused.text
            assert refused.json() == {"detail": "missing_principal"}
            assert not (projects / "shared").exists()

            saved = http.post(
                "/api/project/save",
                json=payload,
                headers={"x-studio-principal": "workspace-author"},
            )
            assert saved.status_code == 200, saved.text
            assert saved.json()["revision"] == 1
            assert (projects / "shared" / "head.json").is_file()
    finally:
        app.state.studio_job_manager.close()
