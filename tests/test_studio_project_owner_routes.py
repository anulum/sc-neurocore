# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Contracts of the administration of project owners

"""Upgrade a server 4.2.0 with accounts and hand its projects to their authors over HTTP."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform import StudioRuntimeSettings
from sc_neurocore.studio.project_paths import PROJECT_ROOT_ENV
from sc_neurocore.studio.workspace_upgrade import COPY_DIR, ProjectCopyRefused
from tests.studio_projects_4_2_0 import TRASHED, lay_out

OWNERS = "/api/studio/projects/owners"
_ROLES = {
    "alice": ["studio.viewer"],
    "bob": ["studio.viewer"],
    "operator": ["studio.admin", "studio.viewer"],
}


def _as(principal: str) -> dict[str, str]:
    """Return the authentication of one account."""
    return {"authorization": f"Bearer {principal}-secret"}


def _owner(name: str) -> str:
    """Return the address that changes the owner of a project."""
    return f"/api/studio/projects/{name}/owner"


def _identities(folder: Path, **changes: dict[str, object]) -> Path:
    """Write the accounts, each with its changed fields."""
    path = folder / "private" / "identities.json"
    path.parent.mkdir(mode=0o700, exist_ok=True)
    accounts = [
        {
            "principal_id": principal,
            "roles": roles,
            "token_sha256": hashlib.sha256(f"{principal}-secret".encode()).hexdigest(),
            **changes.get(principal, {}),
        }
        for principal, roles in _ROLES.items()
    ]
    path.write_text(
        json.dumps(
            {"schema_version": "sc-neurocore.studio.identity.v1", "service_accounts": accounts}
        ),
        encoding="utf-8",
    )
    path.chmod(0o600)
    return path


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Give Studio the projects of a server 4.2.0."""
    lay_out(tmp_path / "projects")
    monkeypatch.setenv(PROJECT_ROOT_ENV, str(tmp_path / "projects"))
    return tmp_path / "projects"


@pytest.fixture
def start(root: Path, tmp_path: Path) -> Callable[..., TestClient]:
    """Start Studio with accounts; a small rotation size makes the audit log rotate at once."""

    def _start(*, audit_rotation_bytes: int | None = None) -> TestClient:
        settings = StudioRuntimeSettings(
            job_root_path=str(tmp_path / "jobs"),
            enforce_route_policies=True,
            identity_file_path=str(_identities(tmp_path)),
            allow_header_principal=False,
            audit_log_path=str(tmp_path / "audit" / "studio.jsonl"),
            audit_retained_files=1,
            audit_rotation_bytes=audit_rotation_bytes,
        )
        return TestClient(
            create_app(settings),
            base_url="http://127.0.0.1",
            headers={"sec-fetch-site": "none"},
        )

    return _start


def _names(client: TestClient, principal: str) -> list[str]:
    """Return the projects that an account sees."""
    return [
        entry["name"] for entry in client.get("/api/project/list", headers=_as(principal)).json()
    ]


def test_the_authors_get_their_projects_back(
    start: Callable[..., TestClient], root: Path, tmp_path: Path
) -> None:
    """The server keeps a copy, shows nobody's projects to the operator and hands them over."""
    client = start()
    assert (root / COPY_DIR).is_dir()
    assert (_names(client, "alice"), _names(client, "bob")) == ([], [])
    listed = client.get(OWNERS, headers=_as("operator")).json()["projects"]
    assert [(entry["name"], entry["owner"], entry["owner_active"]) for entry in listed] == [
        ("bobwork", None, False),
        ("flat", None, False),
        ("study", None, False),
    ]

    given = client.post(
        _owner("study"),
        headers=_as("operator"),
        json={"owner": "alice", "project_id": listed[2]["project_id"]},
    )

    assert (given.status_code, given.json()) == (
        200,
        {"changed": True, "name": "study", "owner": "alice", "previous_owner": None},
    )
    assert _names(client, "alice") == ["study"]
    assert client.get("/api/project/load/study", headers=_as("bob")).status_code == 404
    comments = client.get("/api/project/study/comments?revision=1", headers=_as("alice")).json()
    assert [entry["body"] for entry in comments["comments"]] == ["Is this the right start?"]
    log = (tmp_path / "audit" / "studio.jsonl").read_text(encoding="utf-8").splitlines()
    changes = [json.loads(line) for line in log if "owner None to" in line]
    assert [(entry["principal_id"], entry["reason"]) for entry in changes] == [
        ("operator", "project 'study': owner None to 'alice'")
    ]
    assert "secret" not in "".join(log)


def test_a_project_from_the_trash_is_restored_and_then_given(
    start: Callable[..., TestClient],
) -> None:
    """Its author can neither see nor restore it before."""
    client = start()
    assert client.get("/api/project/deleted", headers=_as("alice")).json() == {"deleted": []}
    token = {"token": TRASHED}
    assert client.post("/api/project/restore", headers=_as("alice"), json=token).status_code == 404
    assert (
        client.post("/api/project/restore", headers=_as("operator"), json=token).status_code == 200
    )

    given = client.post(_owner("thrown-away"), headers=_as("operator"), json={"owner": "alice"})

    assert given.status_code == 200
    assert _names(client, "alice") == ["thrown-away"]


def test_only_an_administrator_reads_or_changes_owners(start: Callable[..., TestClient]) -> None:
    """An account cannot take a project, and without one nothing is answered."""
    client = start()
    for headers, status in ((_as("alice"), 403), ({}, 401)):
        assert client.get(OWNERS, headers=headers).status_code == status
        refused = client.post(_owner("study"), headers=headers, json={"owner": "alice"})
        assert refused.status_code == status
    assert _names(client, "alice") == []


@pytest.mark.parametrize(
    ("name", "body", "status", "text"),
    [
        ("study", {"owner": "nobody"}, 422, "No account that can sign in"),
        ("study", {"owner": "local"}, 422, "No account that can sign in"),
        ("study", {"owner": ""}, 422, "owner"),
        ("study", {"owner": "alice", "force": True}, 422, "force"),
        ("absent", {"owner": "alice"}, 404, "Project not found"),
        ("a:b", {"owner": "alice"}, 422, "Invalid project name"),
        ("study", {"owner": "alice", "current_owner": "bob"}, 409, "belongs to nobody"),
        ("study", {"owner": "alice", "project_id": "another"}, 409, "no longer holds"),
    ],
)
def test_a_wrong_assignment_says_what_is_wrong(
    start: Callable[..., TestClient], name: str, body: dict[str, object], status: int, text: str
) -> None:
    """Nothing is changed, and the answer names the part to repair."""
    client = start()

    refused = client.post(_owner(name), headers=_as("operator"), json=body)

    assert (refused.status_code, text in refused.text) == (status, True), refused.text
    owners = client.get(OWNERS, headers=_as("operator")).json()["projects"]
    assert {entry["owner"] for entry in owners} == {None}


def test_a_project_leaves_an_account_that_cannot_sign_in(
    start: Callable[..., TestClient], tmp_path: Path
) -> None:
    """Neither a deactivated nor an expired account receives one."""
    client = start()
    client.post(_owner("study"), headers=_as("operator"), json={"owner": "alice"})
    past = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
    _identities(tmp_path, alice={"active": False}, bob={"expires_at_utc": past})

    listed = client.get(OWNERS, headers=_as("operator")).json()["projects"]
    assert [entry["owner_active"] for entry in listed if entry["name"] == "study"] == [False]
    for owner in ("alice", "bob"):
        refused = client.post(_owner("flat"), headers=_as("operator"), json={"owner": owner})
        assert refused.status_code == 422
    moved = client.post(
        _owner("study"),
        headers=_as("operator"),
        json={"owner": "operator", "current_owner": "alice"},
    )
    assert moved.json()["previous_owner"] == "alice"


def test_an_unrecorded_change_is_not_made(start: Callable[..., TestClient], tmp_path: Path) -> None:
    """The change is recorded first; without the record the project keeps its owner."""
    client = start(audit_rotation_bytes=1)
    blocked = tmp_path / "audit" / "studio.jsonl.1"
    blocked.mkdir(parents=True)

    refused = client.post(_owner("study"), headers=_as("operator"), json={"owner": "alice"})

    assert (refused.status_code, refused.json()["detail"]) == (503, "audit_append_failed")
    blocked.rmdir()
    assert _names(client, "alice") == []


def test_accounts_that_cannot_be_read_stop_both_routes(
    start: Callable[..., TestClient], tmp_path: Path
) -> None:
    """A damaged file answers 503, a Studio without accounts 409, and neither names a path."""
    client = start()
    (tmp_path / "private" / "identities.json").write_text("{", encoding="utf-8")
    damaged = client.get(OWNERS, headers=_as("operator"))
    assert (damaged.status_code, damaged.json()["detail"]) == (503, "identity_store_unhealthy")

    with TestClient(
        create_app(StudioRuntimeSettings(job_root_path=str(tmp_path / "local-jobs"))),
        base_url="http://127.0.0.1",
        headers={"sec-fetch-site": "none"},
    ) as local:
        refused = local.post(_owner("study"), json={"owner": "alice"})
    assert (refused.status_code, refused.json()["detail"]) == (409, "identity_store_unavailable")


def test_the_local_studio_makes_no_copy(root: Path, tmp_path: Path) -> None:
    """One user needs none: every version shows that user everything."""
    create_app(StudioRuntimeSettings(job_root_path=str(tmp_path / "jobs")))
    assert not (root / COPY_DIR).exists()


def test_a_server_that_cannot_copy_does_not_start(
    start: Callable[..., TestClient], root: Path, tmp_path: Path
) -> None:
    """No job folder and no audit log is made before the refusal."""
    copied = root / "bobwork" / "revisions" / "1.json"
    copied.chmod(0)
    with pytest.raises(ProjectCopyRefused):
        start()
    assert not (tmp_path / "jobs").exists()
    copied.chmod(0o600)
    start()
