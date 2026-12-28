# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Stored project listing and recovery

"""Exercise workspace catalogue recovery through the running Studio application."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from sc_neurocore.studio.workspace_schema import WorkspaceSchemaError, read_document
from sc_neurocore.studio.project_paths import PROJECT_ROOT_ENV
from tests.test_studio_workspace_routes import STATE, _save
from tests.test_studio_workspace_routes import client as client
from tests.test_studio_workspace_security import _auth, _policy_client


def _damaged_head(fault: str) -> dict[str, dict[str, str]]:
    """Return the public answer when nothing readable says which revision is current."""
    reason = (
        f"the record of the current revision cannot be read: {fault}. A revision can still be "
        "opened by its number. Nothing was changed."
    )
    return {"detail": {"error": "workspace_unreadable", "reason": reason}}


@pytest.mark.parametrize(
    ("member", "damage"),
    [
        ("head.json", b'{"state":'),
        ("head.json", b"\xff"),
        ("revisions/2.json", b'{"state":'),
        ("revisions/2.json", b"\xff"),
    ],
    ids=["truncated-head", "unreadable-head", "truncated-revision", "unreadable-revision"],
)
def test_project_listing_keeps_workspaces_readable_after_storage_damage(
    client: TestClient, tmp_path: Path, member: str, damage: bytes
) -> None:
    """Keep healthy projects visible and retain the readable history of a damaged one."""
    _save(client, "affected", STATE, None)
    latest = {**STATE, "lab_note": "keep the current revision"}
    _save(client, "affected", latest, 1)
    _save(client, "healthy", {"lab_note": "independent workspace"}, None)
    path = tmp_path / "projects" / "affected" / member
    original = path.read_bytes()
    path.write_bytes(damage)

    response = client.get("/api/project/list")

    assert response.status_code == 200
    projects = {entry["name"]: entry for entry in response.json()}
    assert set(projects) == {"affected", "healthy"}
    assert projects["affected"]["revision"] is None
    assert projects["affected"]["saved_at"] is None
    assert projects["affected"]["revision_count"] == (2 if member == "head.json" else 1)
    assert projects["healthy"]["revision"] == 1
    assert client.get("/api/project/load/healthy").json()["state"] == {
        "lab_note": "independent workspace"
    }
    assert client.get("/api/project/load/affected?revision=1").json()["state"] == STATE
    assert path.read_bytes() == damage

    path.write_bytes(original)
    refreshed = client.get("/api/project/list")
    assert refreshed.status_code == 200
    recovered = {entry["name"]: entry for entry in refreshed.json()}
    assert recovered["affected"]["revision"] == 2
    assert recovered["affected"]["revision_count"] == 2
    assert client.get("/api/project/load/affected").json()["state"] == latest


@pytest.mark.parametrize("revision", ["unavailable", True, 0])
def test_project_listing_reports_a_head_with_invalid_revision_metadata(
    client: TestClient, tmp_path: Path, revision: object
) -> None:
    """Treat an invalid head reference as unavailable while retaining older states.

    A save is refused as well, also one that expects the number the reference compares equal
    to: it would write a sound head over the damage that the list reports.
    """
    _save(client, "drifted", STATE, None)
    path = tmp_path / "projects" / "drifted" / "head.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    document["state"]["revision"] = revision
    damaged_head = json.dumps(document).encode("utf-8")
    path.write_bytes(damaged_head)

    response = client.get("/api/project/list")

    assert response.status_code == 200
    assert response.json()[0]["revision"] is None
    assert client.get("/api/project/load/drifted").status_code == 422
    for expected in (0, 1):
        refused = client.post(
            "/api/project/save",
            json={"name": "drifted", "state": {"note": "later"}, "expected_revision": expected},
        )
        assert (refused.status_code, refused.json()) == (
            422,
            _damaged_head("the workspace head must name a positive integer revision"),
        )
    assert path.read_bytes() == damaged_head
    assert client.get("/api/project/load/drifted?revision=1").json()["state"] == STATE


@pytest.mark.parametrize(
    "schema_number", ["unavailable", 1.5, True], ids=["text", "fractional", "boolean"]
)
def test_unreadable_schema_metadata_leaves_other_projects_visible(
    client: TestClient, tmp_path: Path, schema_number: object
) -> None:
    """Preserve readable history when the current schema marker is invalid."""
    _save(client, "affected", STATE, None)
    _save(client, "healthy", STATE, None)
    path = tmp_path / "projects" / "affected" / "head.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    document["schema_number"] = schema_number
    damaged_head = json.dumps(document).encode("utf-8")
    path.write_bytes(damaged_head)

    listed = client.get("/api/project/list")

    assert listed.status_code == 200
    assert [(item["name"], item["revision"]) for item in listed.json()] == [
        ("affected", None),
        ("healthy", 1),
    ]
    rejected = client.get("/api/project/load/affected")
    assert rejected.status_code == 422
    assert rejected.json() == _damaged_head("the workspace schema number must be an integer")
    assert client.get("/api/project/load/affected?revision=1").json()["state"] == STATE
    assert path.read_bytes() == damaged_head


@pytest.mark.parametrize("schema_number", [1.0, "1"], ids=["integral-number", "integer-text"])
def test_workspace_reopens_an_exact_legacy_schema_number(
    client: TestClient, tmp_path: Path, schema_number: object
) -> None:
    """Read older exact representations without rewriting the saved head."""
    _save(client, "legacy", STATE, None)
    head = tmp_path / "projects" / "legacy" / "head.json"
    document = json.loads(head.read_text(encoding="utf-8"))
    document["schema_number"] = schema_number
    original = json.dumps(document).encode("utf-8")
    head.write_bytes(original)

    reopened = client.get("/api/project/load/legacy")
    assert reopened.status_code == 200
    assert reopened.json()["state"] == STATE
    assert head.read_bytes() == original


def test_catalogue_keeps_unreadable_owner_metadata_out_of_account_lists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Separate account-scoped listings from administrative recovery."""
    projects, app = _policy_client(tmp_path)
    monkeypatch.setenv(PROJECT_ROOT_ENV, str(projects))
    alice = _auth("alice-secret")
    admin = _auth("admin-secret")
    with app:
        for name in ("affected", "healthy"):
            saved = app.post(
                "/api/project/save", json={"name": name, "state": STATE}, headers=alice
            )
            assert saved.status_code == 200
        head = projects / "affected" / "head.json"
        original = head.read_bytes()
        head.write_bytes(b'{"state":')

        owner_listing = app.get("/api/project/list", headers=alice)
        admin_listing = app.get("/api/project/list", headers=admin)
        assert owner_listing.status_code == admin_listing.status_code == 200
        assert [(row["name"], row["revision"]) for row in owner_listing.json()] == [("healthy", 1)]
        assert [(row["name"], row["revision"]) for row in admin_listing.json()] == [
            ("affected", None),
            ("healthy", 1),
        ]
        head.write_bytes(original)
        reopened = app.get("/api/project/load/affected", headers=alice)
        assert reopened.status_code == 200
        assert reopened.json()["state"] == STATE


def test_workspace_reader_reports_a_missing_real_file_and_reopens_a_saved_revision(
    client: TestClient, tmp_path: Path
) -> None:
    """Preserve the reader's filesystem diagnostic and successful read after saving."""
    revision = tmp_path / "projects" / "source" / "revisions" / "1.json"
    with pytest.raises(WorkspaceSchemaError, match="workspace revision could not be read"):
        read_document(revision)

    _save(client, "source", STATE, None)
    assert read_document(revision)["state"] == STATE
