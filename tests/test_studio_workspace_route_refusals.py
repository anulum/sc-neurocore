# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Workspace request refusals and recovery over HTTP

"""Prove workspace request validation leaves the real store recoverable."""

from __future__ import annotations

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
