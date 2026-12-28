# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests that a view writes only into the project it opened

"""A view that still shows a deleted project does not act on its successor.

A project can be deleted and another one saved under its name. Both begin at revision 1, so a
view of the first one saved over the second, left comments on it, and copied it. Each project
is known by its oldest stored revision. The files of release 4.3.0 in these cases were written
by that release.
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx2
import pytest
from starlette.testclient import TestClient

from sc_neurocore.studio.workspace_store import (
    WorkspaceAccessDenied,
    WorkspaceReplaced,
    WorkspaceStore,
)
from tests.test_studio_workspace_listing import client as client
from tests.test_studio_workspace_listing import root as root

from tools.host_limits import time_limit

ADEX = {"selectedModelName": "AdExNeuron"}
LIF = {"selectedModelName": "LIFNeuron"}
REPLACED = {
    "error": "workspace_replaced",
    "reason": (
        "this name no longer holds the project that was opened; save the work under another "
        "name, or open the project again. Nothing was changed."
    ),
}


def _answer(response: httpx2.Response) -> dict[str, Any]:
    """Return the body of a request that succeeded."""
    assert response.status_code == 200, response.text
    body: dict[str, Any] = response.json()
    return body


def _save(
    client: TestClient, state: dict[str, str], revision: int | None, project: str | None = None
) -> httpx2.Response:
    """Save the project ``study`` as a view that opened ``project`` at ``revision``."""
    return client.post(
        "/api/project/save",
        json={
            "name": "study",
            "state": state,
            "expected_revision": revision,
            "project_id": project,
        },
    )


def _files(root: Path) -> dict[str, bytes]:
    """Return every file of the live projects and of the trash, without the locks."""
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file() and ".locks" not in path.parts
    }


def _replace(client: TestClient) -> tuple[str, str]:
    """Delete one project, save another under its name, and return the ids of both."""
    first = _answer(_save(client, ADEX, None))["project_id"]
    _answer(client.delete("/api/project/study", params={"project_id": first}))
    second = _answer(_save(client, LIF, None))["project_id"]
    return first, second


def _stale_save(client: TestClient, project: str | None) -> httpx2.Response:
    """Save the first project once more."""
    return _save(client, {**ADEX, "note": "unsaved"}, 1, project)


def _stale_comment(client: TestClient, project: str | None) -> httpx2.Response:
    """Comment on revision 1 of the first project."""
    return client.post(
        "/api/project/study/revisions/1/comments",
        json={"body": "Why AdEx?", "project_id": project},
    )


def _stale_deletion(client: TestClient, project: str | None) -> httpx2.Response:
    """Delete the first project from an old list."""
    return client.delete("/api/project/study", params={"project_id": project} if project else None)


def _stale_branch(client: TestClient, project: str | None) -> httpx2.Response:
    """Keep an edit of the first project as a branch."""
    return client.post(
        "/api/project/study/branch-refused-edit",
        json={"state": ADEX, "base_revision": 1, "project_id": project},
    )


def _stale_copy(client: TestClient, project: str | None) -> httpx2.Response:
    """Copy revision 1 of the first project."""
    return client.post(
        "/api/project/study/fork",
        json={"new_name": "copy", "revision": 1, "project_id": project},
    )


def _stale_export(client: TestClient, project: str | None) -> httpx2.Response:
    """Export revision 1 of the first project."""
    params = {"revision": "1"} | ({"project_id": project} if project else {})
    return client.get("/api/project/study/export", params=params)


def _stale_bundle(client: TestClient, project: str | None) -> httpx2.Response:
    """Put the first project into an evidence bundle."""
    return client.post(
        "/api/studio/evidence/bundle",
        json={"include_audit": False, "project_name": "study", "project_id": project},
    )


def _stale_datasets(client: TestClient, project: str | None) -> httpx2.Response:
    """List the recordings of the first project; the answer names no project."""
    params = {"project_id": project} if project else None
    return client.get("/api/project/study/datasets", params=params)


REQUESTS = pytest.mark.parametrize(
    "request_from_view",
    [
        _stale_save,
        _stale_comment,
        _stale_deletion,
        _stale_branch,
        _stale_copy,
        _stale_export,
        _stale_bundle,
        _stale_datasets,
    ],
)


@REQUESTS
def test_a_view_of_a_deleted_project_does_not_act_on_its_successor(
    client: TestClient,
    root: Path,
    request_from_view: Callable[[TestClient, str | None], httpx2.Response],
) -> None:
    """Refuse the request, keep both projects, and accept it for the project that is there."""
    first, second = _replace(client)
    assert first != second
    before = _files(root)

    refused = request_from_view(client, first)

    assert refused.status_code == 409
    assert refused.json() == {"detail": REPLACED}
    assert _files(root) == before
    assert request_from_view(client, second).status_code == 200


@REQUESTS
def test_a_caller_that_names_no_project_is_judged_by_the_revision(
    client: TestClient,
    request_from_view: Callable[[TestClient, str | None], httpx2.Response],
) -> None:
    """Serve clients from before project ids as they were served."""
    _replace(client)
    assert request_from_view(client, None).status_code == 200


def test_a_recording_is_not_attached_to_the_successor_of_its_project(
    client: TestClient, root: Path
) -> None:
    """Judge the project before the job, which is no import of a recording here."""
    first, second = _replace(client)
    job = _answer(_stale_bundle(client, second))["job_id"]
    before = _files(root)

    def attach(project: str | None) -> httpx2.Response:
        request = {"job_id": job, "expected_revision": 1, "project_id": project}
        return client.post("/api/project/study/datasets", json=request)

    refused = attach(first)

    assert (refused.status_code, refused.json()["detail"]) == (409, REPLACED)
    assert _files(root) == before
    for accepted in (second, None):
        judged = attach(accepted)
        assert (judged.status_code, judged.json()["detail"]) == (
            404,
            "Project, recording or dataset not found.",
        )


def test_an_evidence_bundle_names_a_project_only_by_its_name(client: TestClient) -> None:
    """Refuse a project id that belongs to no named project of the bundle."""
    project = _answer(_save(client, ADEX, None))["project_id"]
    refused = client.post("/api/studio/evidence/bundle", json={"project_id": project})
    assert refused.status_code == 422
    assert "project_id requires project_name" in refused.text


def test_the_replay_of_another_route_is_not_compared_with_the_project(client: TestClient) -> None:
    """Only the receipt of a save says what the project beside it holds."""
    _answer(_save(client, ADEX, None))
    replay = {"method": "POST", "route": "/api/compile", "request_sha256": "0" * 64}
    bundle = {"include_audit": False, "project_name": "study", "command_replay": replay}

    assert _answer(client.post("/api/studio/evidence/bundle", json=bundle))["job_id"]

    replay["route"] = "/api/project/save"
    refused = client.post("/api/studio/evidence/bundle", json=bundle)
    assert (refused.status_code, refused.json()["detail"]) == (409, "project_receipt_mismatch")


def test_a_view_of_a_deleted_project_is_refused_while_the_name_is_free(
    client: TestClient, root: Path
) -> None:
    """Do not create a project from a view whose project is in the trash."""
    first = _answer(_save(client, ADEX, None))["project_id"]
    _answer(client.delete("/api/project/study"))

    refused = _stale_save(client, first)

    assert (refused.status_code, refused.json()["detail"]) == (409, REPLACED)
    others = [_stale_comment, _stale_deletion, _stale_branch, _stale_copy, _stale_export]
    for request_from_view in [*others, _stale_bundle, _stale_datasets]:
        assert request_from_view(client, first).status_code == 404
    assert not (root / "study").exists()


def test_a_restored_project_is_the_one_that_was_deleted(client: TestClient) -> None:
    """Continue the view of the first project after it came back from the trash."""
    first, second = _replace(client)
    _answer(_save(client, LIF, 1, second))
    _answer(client.delete("/api/project/study", params={"project_id": second}))
    deleted = _answer(client.get("/api/project/deleted"))["deleted"]
    assert [(entry["project_id"], entry["revision"]) for entry in deleted] == [
        (second, 2),
        (first, 1),
    ]
    assert deleted[0]["deleted_at"] >= deleted[0]["saved_at"] >= deleted[1]["saved_at"]

    restored = _answer(client.post("/api/project/restore", json={"token": deleted[1]["token"]}))

    assert restored == {"restored": "study", "revision": 1, "project_id": first}
    assert _stale_save(client, second).status_code == 409
    assert _answer(_stale_save(client, first))["revision"] == 2


def test_deleted_projects_are_listed_by_the_time_of_their_deletion(root: Path) -> None:
    """Put the last deletion first, whatever the names are, and unknown times last."""
    times = iter(range(1, 100))
    store = WorkspaceStore(root=root, clock=lambda: float(next(times)))
    names = ["beta", "gamma", "alpha", "beta"]
    for name in names:
        store.save(name, ADEX, expected_revision=None)
        store.delete(name)
    (root / ".trash" / "zeta.yesterday").mkdir()

    assert [entry["name"] for entry in store.deleted()] == [*reversed(names), "zeta"]


@pytest.mark.parametrize("head", [None, b"{", b'{"state": {"revision": "1"}}'])
def test_a_deleted_project_without_a_usable_head_is_listed_with_what_is_known(
    root: Path, head: bytes | None
) -> None:
    """Keep the entry and its token, and leave out what only the head would tell."""
    store = WorkspaceStore(root=root)
    project = store.save("study", ADEX, expected_revision=None).project_id
    path = root / "study" / "head.json"
    path.unlink()
    if head is not None:
        path.write_bytes(head)
    token = store.delete("study").name

    (entry,) = store.deleted()

    assert (entry["project_id"], entry["token"]) == (project, token)
    assert (entry["revision"], entry["saved_at"]) == (None, None)


def test_every_answer_about_a_project_names_it(client: TestClient) -> None:
    """Report the same id wherever a view can learn it, and another one for every copy."""
    project = _answer(_save(client, ADEX, None))["project_id"]
    assert _answer(_save(client, LIF, 1, project))["project_id"] == project
    assert _answer(client.get("/api/project/load/study"))["project_id"] == project
    old = _answer(client.get("/api/project/load/study", params={"revision": 1}))
    assert (old["state"], old["project_id"]) == (ADEX, project)
    history = _answer(client.get("/api/project/study/revisions"))["revisions"]
    assert [revision["project_id"] for revision in history] == [project, project]
    assert _answer(client.get("/api/project/study/comments"))["project_id"] == project
    assert client.get("/api/project/list").json()[0]["project_id"] == project

    document = _answer(client.get("/api/project/study/export"))
    assert "project_id" not in document
    copies = [
        _answer(client.post("/api/project/study/fork", json={"new_name": "fork"})),
        _answer(_stale_branch(client, project)),
        _answer(client.post("/api/project/import", json={"name": "copy", "document": document})),
    ]
    listed = {
        entry["name"]: entry["project_id"] for entry in client.get("/api/project/list").json()
    }
    assert [copy["project_id"] for copy in copies] == [
        listed["fork"],
        listed["study (from revision 1)"],
        listed["copy"],
    ]
    assert len({project, *(copy["project_id"] for copy in copies)}) == 4


@pytest.mark.parametrize("path", ["save", "study/branch-refused-edit"])
@pytest.mark.parametrize("project", [7, ["a"], True, {}])
def test_a_project_id_that_is_no_text_is_refused(
    client: TestClient, path: str, project: object
) -> None:
    """Name the field instead of ignoring what the client meant."""
    body = {"name": "study", "state": ADEX, "base_revision": 1, "project_id": project}
    refused = client.post(f"/api/project/{path}", json=body)
    assert refused.status_code == 422
    assert refused.json()["detail"].startswith("project_id must be the text")


def test_the_comparison_tells_an_account_nothing_about_a_project_of_another(root: Path) -> None:
    """Answer for a stated project as for a name that the account may not use."""
    store = WorkspaceStore(root=root)
    project = store.save("study", ADEX, expected_revision=None, owner="ada").project_id

    for stated in (project, "0" * 64, None):
        with pytest.raises(WorkspaceAccessDenied):
            store.save(
                "study", LIF, expected_revision=1, actor="ben", is_admin=False, project_id=stated
            )
        with pytest.raises(KeyError):
            store.delete("study", actor="ben", is_admin=False, project_id=stated)
        with pytest.raises(KeyError):
            store.branch_conflicting_edit(
                "study", LIF, base_revision=1, actor="ben", is_admin=False, project_id=stated
            )
    assert store.list_workspaces()[0]["revision_count"] == 1


def test_a_project_that_is_replaced_before_the_write_gets_its_turn_is_not_written(
    root: Path,
) -> None:
    """Compare the project while it is held, not before another writer releases the name."""
    store = WorkspaceStore(root=root)
    first = store.save("study", ADEX, expected_revision=None).project_id
    refused: list[str] = []
    waiting = threading.Event()

    def save_the_first() -> None:
        """Ask for a save that has to wait for the writer that replaces the project."""
        waiting.set()
        try:
            store.save("study", ADEX, expected_revision=1, project_id=first)
        except WorkspaceReplaced as error:
            refused.append(str(error))

    with store.lock("study"):
        late = threading.Thread(target=save_the_first)
        late.start()
        assert waiting.wait(time_limit(5))
        store.delete("study")
        store.save("study", LIF, expected_revision=None)
    late.join(time_limit(30))

    assert refused == [REPLACED["reason"]]
    assert store.load("study")["state"] == LIF


@pytest.mark.parametrize("damage", [b"", b"{", b'{"state": {}}', b"\xff"])
def test_the_oldest_file_names_the_project_whatever_it_holds(root: Path, damage: bytes) -> None:
    """Take the digest of the bytes of the lowest number, and skip files that are no revision."""
    store = WorkspaceStore(root=root)
    store.save("study", ADEX, expected_revision=None)
    store.save("study", LIF, expected_revision=1)
    revisions = root / "study" / "revisions"
    (revisions / "1.json").write_bytes(damage)
    (revisions / "0.json").write_bytes(b"no revision")
    (revisions / "01.json").write_bytes(b"no revision")

    document, project = store.load_project("study")

    assert (document["state"], project) == (LIF, hashlib.sha256(damage).hexdigest())
    assert store.save("study", ADEX, expected_revision=2, project_id=project).revision == 3


def test_a_project_whose_oldest_file_cannot_be_opened_has_no_id(root: Path) -> None:
    """Refuse a stated project that cannot be compared, and serve the rest."""
    store = WorkspaceStore(root=root)
    project = store.save("study", ADEX, expected_revision=None).project_id
    store.save("study", LIF, expected_revision=1)
    oldest = root / "study" / "revisions" / "1.json"
    oldest.unlink()
    oldest.mkdir()

    assert store.load_project("study")[1] is None
    assert store.list_workspaces()[0]["project_id"] is None
    with pytest.raises(WorkspaceReplaced):
        store.save("study", ADEX, expected_revision=2, project_id=project)
    assert store.save("study", ADEX, expected_revision=2).revision == 3


def test_a_project_whose_revisions_are_gone_has_no_id(root: Path) -> None:
    """List it without an id, before and after its deletion, and refuse every stated one."""
    store = WorkspaceStore(root=root)
    project = store.save("study", ADEX, expected_revision=None).project_id
    (root / "study" / "revisions" / "1.json").unlink()

    assert store.list_workspaces()[0]["project_id"] is None
    with pytest.raises(WorkspaceReplaced):
        store.delete("study", project_id=project)
    store.delete("study")
    assert store.deleted()[0]["project_id"] is None


def test_a_file_from_before_revisions_gets_its_id_when_it_is_opened(
    client: TestClient, root: Path
) -> None:
    """List it without an id, because the list writes nothing, and keep the id from then on."""
    flat = {"name": "study", "saved_at": 1.5, "version": "0.3.0", "state": ADEX}
    root.mkdir(exist_ok=True)
    (root / "study.json").write_text(json.dumps(flat), encoding="utf-8")
    assert client.get("/api/project/list").json()[0]["project_id"] is None

    project = _answer(client.get("/api/project/load/study"))["project_id"]

    assert client.get("/api/project/list").json()[0]["project_id"] == project
    assert _answer(_save(client, LIF, 1, project))["project_id"] == project


def _released(revision: int, parent: str, saved_at: str, note: str) -> dict[str, str]:
    """Return the two files that release 4.3.0 wrote for one save."""
    schema = '  "schema_number": 1,\n  "schema_version": "studio.workspace.v1",\n  "state": {\n'
    return {
        f"revisions/{revision}.json": (
            f'{{\n  "name": "study",\n  "parent": {parent},\n  "revision": {revision},\n'
            f'  "saved_at": {saved_at},\n{schema}    "note": "{note}"\n  }},\n'
            '  "version": "0.3.0"\n}\n'
        ),
        "head.json": (
            f'{{\n  "name": "study",\n  "owner": "ada",\n{schema}'
            f'    "revision": {revision},\n    "saved_at": {saved_at}\n  }}\n}}\n'
        ),
    }


def test_a_project_of_release_4_3_0_keeps_its_id_through_both_releases(root: Path) -> None:
    """Know a project that the release wrote, this one continued and the release saved again."""
    workspace = root / "study"
    (workspace / "revisions").mkdir(parents=True)
    for name, text in _released(1, "null", "1766000000.25", "written by 4.3.0").items():
        (workspace / name).write_text(text, encoding="utf-8")
    store = WorkspaceStore(root=root, clock=lambda: 1766000100.0)
    project = "b9dbcd86242e7c75c67a6a71a9c172dc2d866e1ab1eafd586c398703ab4efd7e"

    assert store.load_project("study")[1] == project
    ours = store.save("study", LIF, expected_revision=1, project_id=project)
    assert (ours.revision, ours.project_id) == (2, project)
    assert set(json.loads((workspace / "head.json").read_text(encoding="utf-8"))) == {
        "name",
        "owner",
        "schema_number",
        "schema_version",
        "state",
    }

    for name, text in _released(3, "2", "1766000200.5", "continued by 4.3.0").items():
        (workspace / name).write_text(text, encoding="utf-8")
    document, continued = store.load_project("study")
    assert (document["state"], continued) == ({"note": "continued by 4.3.0"}, project)
    assert store.save("study", ADEX, expected_revision=3, project_id=project).revision == 4
