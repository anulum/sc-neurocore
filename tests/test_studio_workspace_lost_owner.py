# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests that no account takes over a project that lost its owner

"""No account becomes the owner of stored work by saving a project of the same name.

The head of a project records its owner. A project that lost the head counted as unused, so
the next account that saved under the name owned the revisions, comments and datasets that
were still there. These cases take the head away and act as accounts of a real identity file.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform import StudioRuntimeSettings
from sc_neurocore.studio.project_paths import PROJECT_ROOT_ENV
from sc_neurocore.studio.workspace_store import WorkspaceStore
from tests.test_studio_workspace_listing import root as root

_WORK = {"note": "of alice"}


def _as(principal: str) -> dict[str, str]:
    """Return the authentication of one account."""
    return {"authorization": f"Bearer {principal}-secret"}


@pytest.fixture
def client(root: Path, tmp_path: Path) -> Iterator[TestClient]:
    """Serve the application to two accounts and an administrator."""
    identities = tmp_path / "identities.json"
    accounts = [
        {
            "principal_id": principal,
            "roles": roles,
            "token_sha256": hashlib.sha256(f"{principal}-secret".encode()).hexdigest(),
        }
        for principal, roles in (
            ("alice", ["studio.viewer"]),
            ("bob", ["studio.viewer"]),
            ("operator", ["studio.admin", "studio.viewer"]),
        )
    ]
    identities.write_text(
        json.dumps(
            {"schema_version": "sc-neurocore.studio.identity.v1", "service_accounts": accounts}
        ),
        encoding="utf-8",
    )
    settings = StudioRuntimeSettings(
        job_root_path=str(tmp_path / "jobs"),
        enforce_route_policies=True,
        identity_file_path=str(identities),
        allow_header_principal=False,
    )
    previous = os.environ.get(PROJECT_ROOT_ENV)
    os.environ[PROJECT_ROOT_ENV] = str(root)
    try:
        with TestClient(
            create_app(settings),
            base_url="http://127.0.0.1",
            headers={"sec-fetch-site": "none"},
        ) as running:
            yield running
    finally:
        if previous is None:
            del os.environ[PROJECT_ROOT_ENV]
        else:
            os.environ[PROJECT_ROOT_ENV] = previous


def _everything(workspace: Path) -> None:
    """Keep the revision and its comment."""


def _only_the_comment(workspace: Path) -> None:
    """Lose the revisions as well."""
    shutil.rmtree(workspace / "revisions")


def _only_a_dataset(workspace: Path) -> None:
    """Keep nothing but a directory of attached data."""
    shutil.rmtree(workspace / "revisions")
    (workspace / "review.jsonl").unlink()
    (workspace / "datasets" / "recording").mkdir(parents=True)


@pytest.mark.parametrize("kept", [_everything, _only_the_comment, _only_a_dataset])
def test_an_account_cannot_take_over_what_is_left_of_a_project(
    client: TestClient, root: Path, kept: Callable[[Path], None]
) -> None:
    """Refuse the name to every account, on every way that creates a project."""
    saved = client.post(
        "/api/project/save", json={"name": "demo", "state": _WORK}, headers=_as("alice")
    )
    assert saved.status_code == 200, saved.text
    posted = client.post(
        "/api/project/demo/revisions/1/comments", json={"body": "Private."}, headers=_as("alice")
    )
    assert posted.status_code == 200, posted.text
    own = client.post(
        "/api/project/save", json={"name": "own", "state": {"note": "of bob"}}, headers=_as("bob")
    )
    assert own.status_code == 200, own.text
    (root / "demo" / "head.json").unlink()
    kept(root / "demo")
    before = {
        path: path.read_bytes() if path.is_file() else None for path in (root / "demo").rglob("*")
    }

    answers = [
        client.post("/api/project/save", json={"name": "demo", "state": {}}, headers=_as(principal))
        for principal in ("bob", "alice")
    ]
    answers += [
        client.post("/api/project/own/fork", json={"new_name": "demo"}, headers=_as("bob")),
        client.post(
            "/api/project/import",
            json={"name": "demo", "document": {"state": {}}},
            headers=_as("bob"),
        ),
        client.post(
            "/api/project/own/branch-refused-edit",
            json={"state": {}, "base_revision": 1, "branch_name": "demo"},
            headers=_as("bob"),
        ),
    ]

    assert [(answer.status_code, answer.json()) for answer in answers] == [
        (403, {"detail": "Project access denied"})
    ] * len(answers)
    for read in ("load/demo", "load/demo?revision=1", "demo/revisions", "demo/comments"):
        answer = client.get(f"/api/project/{read}", headers=_as("bob"))
        assert "alice" not in answer.text and "Private" not in answer.text
        assert answer.status_code == 404
    after = {
        path: path.read_bytes() if path.is_file() else None for path in (root / "demo").rglob("*")
    }
    assert after == before


def test_an_administrator_recovers_the_project(client: TestClient, root: Path) -> None:
    """Copy the stored revision out, and continue the numbers under the old name."""
    WorkspaceStore(root=root).save(
        "demo", _WORK, expected_revision=None, owner="alice", actor="alice", is_admin=False
    )
    (root / "demo" / "head.json").unlink()

    forked = client.post(
        "/api/project/demo/fork",
        json={"new_name": "recovered", "revision": 1},
        headers=_as("operator"),
    )
    saved = client.post(
        "/api/project/save", json={"name": "demo", "state": {}}, headers=_as("operator")
    )

    assert forked.status_code == 200, forked.text
    assert (saved.status_code, saved.json()["revision"]) == (200, 2)
    loaded = client.get("/api/project/load/recovered", headers=_as("operator"))
    assert loaded.json()["state"] == _WORK


def test_the_owner_of_an_interrupted_first_save_starts_again(
    client: TestClient, root: Path
) -> None:
    """Refuse the name until an administrator has handed the work back and freed it."""
    # The project takes new revisions but no new file beside them, so the head is refused.
    (root / "demo" / "revisions").mkdir(parents=True)
    (root / "demo").chmod(0o500)
    try:
        interrupted = client.post(
            "/api/project/save", json={"name": "demo", "state": _WORK}, headers=_as("alice")
        )
    finally:
        (root / "demo").chmod(0o700)
    assert interrupted.status_code == 500, interrupted.text
    assert [path.name for path in (root / "demo").iterdir()] == ["revisions"]
    assert (root / "demo" / "revisions" / "1.json").is_file()

    again = client.post(
        "/api/project/save", json={"name": "demo", "state": _WORK}, headers=_as("alice")
    )
    assert (again.status_code, again.json()) == (403, {"detail": "Project access denied"})
    assert client.get("/api/project/list", headers=_as("alice")).json() == []
    (listed,) = client.get("/api/project/list", headers=_as("operator")).json()
    assert (listed["name"], listed["revision"], listed["revision_count"]) == ("demo", None, 1)

    exported = client.get("/api/project/demo/export?revision=1", headers=_as("operator"))
    assert exported.status_code == 200, exported.text
    deleted = client.delete("/api/project/demo", headers=_as("operator"))
    assert deleted.status_code == 200, deleted.text
    imported = client.post(
        "/api/project/import",
        json={"name": "demo", "document": exported.json()},
        headers=_as("alice"),
    )

    assert (imported.status_code, imported.json()["revision"]) == (200, 1)
    assert client.get("/api/project/load/demo", headers=_as("alice")).json()["state"] == _WORK
    assert client.get("/api/project/load/demo", headers=_as("bob")).status_code == 404


@pytest.mark.parametrize("way", ["save", "import", "fork"])
def test_an_administrator_who_writes_under_the_name_owns_it(
    client: TestClient, root: Path, way: str
) -> None:
    """Keep the former owner out, so the page tells an administrator to delete instead."""
    WorkspaceStore(root=root).save(
        "demo", _WORK, expected_revision=None, owner="alice", actor="alice", is_admin=False
    )
    (root / "demo" / "head.json").unlink()
    other = {"name": "other", "state": _WORK}
    assert client.post("/api/project/save", json=other, headers=_as("operator")).status_code == 200
    route, body = {
        "save": ("save", {"name": "demo", "state": _WORK}),
        "import": ("import", {"name": "demo", "document": {"state": _WORK}}),
        "fork": ("other/fork", {"new_name": "demo"}),
    }[way]

    written = client.post(f"/api/project/{route}", json=body, headers=_as("operator"))

    assert (written.status_code, written.json()["revision"]) == (200, 2)
    assert client.get("/api/project/load/demo", headers=_as("alice")).status_code == 404
    refused = client.post(
        "/api/project/save",
        json={"name": "demo", "state": _WORK, "expected_revision": 2},
        headers=_as("alice"),
    )
    assert refused.status_code == 403


@pytest.mark.parametrize(("principal", "status"), [("alice", 403), ("operator", 409)])
def test_a_save_beside_a_pre_revision_file(
    client: TestClient, root: Path, principal: str, status: int
) -> None:
    """Tell only a caller who may see the project what is stored of it."""
    WorkspaceStore(root=root).save(
        "demo", _WORK, expected_revision=None, owner="alice", actor="alice", is_admin=False
    )
    (root / "demo" / "head.json").unlink()
    (root / "demo.json").write_text(json.dumps({"name": "demo", "state": {}}), encoding="utf-8")

    saved = client.post(
        "/api/project/save", json={"name": "demo", "state": {}}, headers=_as(principal)
    )

    assert saved.status_code == status, saved.text


def test_the_owner_continues_when_the_head_is_back(client: TestClient, root: Path) -> None:
    """Give the project back to its owner alone after an attempt to take it over."""
    saved = client.post(
        "/api/project/save", json={"name": "demo", "state": _WORK}, headers=_as("alice")
    )
    assert saved.status_code == 200, saved.text
    head = root / "demo" / "head.json"
    kept = head.read_bytes()
    head.unlink()
    taken = client.post("/api/project/save", json={"name": "demo", "state": {}}, headers=_as("bob"))
    assert taken.status_code == 403

    head.write_bytes(kept)

    assert client.get("/api/project/load/demo", headers=_as("alice")).json()["state"] == _WORK
    continued = client.post(
        "/api/project/save",
        json={"name": "demo", "state": {"note": "later"}, "expected_revision": 1},
        headers=_as("alice"),
    )
    assert (continued.status_code, continued.json()["revision"]) == (200, 2)
    assert client.get("/api/project/load/demo", headers=_as("bob")).status_code == 404


def test_a_name_in_other_letter_case_opens_nothing_of_the_project(
    client: TestClient, root: Path
) -> None:
    """Show no stored work under ``Demo``, whether the file system tells it from ``demo``."""
    WorkspaceStore(root=root).save(
        "demo", _WORK, expected_revision=None, owner="alice", actor="alice", is_admin=False
    )
    stored = root / "demo" / "revisions" / "1.json"
    before = stored.read_bytes()
    (root / "demo" / "head.json").unlink()
    one_directory = (root / "Demo").exists()

    saved = client.post(
        "/api/project/save", json={"name": "Demo", "state": {"note": "of bob"}}, headers=_as("bob")
    )

    assert saved.status_code == (403 if one_directory else 200)
    for name in ("Demo", "demo"):
        for read in (f"load/{name}?revision=1", f"{name}/revisions", f"{name}/export"):
            assert "alice" not in client.get(f"/api/project/{read}", headers=_as("bob")).text
    assert stored.read_bytes() == before


@pytest.mark.parametrize("left", ["nothing", "an empty project", "an empty list of revisions"])
def test_an_unused_name_stays_free_for_an_account(
    client: TestClient, root: Path, left: str
) -> None:
    """Accept a new project where an early death of a save left no work."""
    if left != "nothing":
        (root / "demo").mkdir(parents=True)
    if left == "an empty list of revisions":
        (root / "demo" / "revisions").mkdir()

    saved = client.post(
        "/api/project/save", json={"name": "demo", "state": _WORK}, headers=_as("alice")
    )

    assert (saved.status_code, saved.json()["revision"]) == (200, 1)
    loaded = client.get("/api/project/load/demo", headers=_as("alice"))
    assert loaded.json()["state"] == _WORK
    assert client.get("/api/project/load/demo", headers=_as("bob")).status_code == 404
