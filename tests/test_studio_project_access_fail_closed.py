# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Project handlers act as the local administrator only in the local profile

"""A project call without a principal is refused wherever route policies are enforced.

The security reading of 2026-12-02 (authenticated upgrade and rollback) asks that the
handler fail closed on its own, independent of the route policy: only the local
single-user profile may act as the local administrator without a principal.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from sc_neurocore.studio.api.design import build_design_router
from sc_neurocore.studio.api.project_datasets import build_project_dataset_router
from sc_neurocore.studio.api.runtime import build_studio_api_context
from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform.settings import StudioRuntimeSettings
from sc_neurocore.studio.project import list_projects, save_project


@pytest.fixture
def workspaces(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Keep the projects of a test in its own folder, with one of another owner.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Sets the folder of the projects for this test.
    tmp_path : Path
        The test's own folder.

    Returns
    -------
    Path
        The folder that holds the projects.
    """
    root = tmp_path / "projects"
    monkeypatch.setenv("SC_NEUROCORE_STUDIO_PROJECT_ROOT", str(root))
    saved = save_project("Theirs", {}, owner="operator-b", actor="operator-b", is_admin=False)
    assert "error" not in saved, saved
    return root


def _without_the_gateway(settings: StudioRuntimeSettings) -> FastAPI:
    """Return an application whose project routes have no gateway before them."""
    app = FastAPI()
    app.include_router(build_design_router(build_studio_api_context(app, settings)))
    return app


def _names(client: TestClient) -> set[str]:
    """Return the names of the workspaces that the caller of a client sees."""
    answer = client.get("/api/project/list")
    assert answer.status_code == 200, answer.text
    return {workspace["name"] for workspace in answer.json()}


def _seen_by(actor: str) -> set[str]:
    """Return the names of the workspaces that an actor without the admin role sees."""
    return {workspace["name"] for workspace in list_projects(actor=actor, is_admin=False)}


def test_the_local_profile_acts_as_the_local_administrator(workspaces: Path) -> None:
    """Without route policies, the single local user administers every workspace."""
    with TestClient(_without_the_gateway(StudioRuntimeSettings())) as client:
        saved = client.post("/api/project/save", json={"name": "Mine", "state": {}})
        assert saved.status_code == 200, saved.text
        assert _names(client) == {"Mine", "Theirs"}
    assert _seen_by("operator-b") == {"Theirs"}


def _enforced(app: FastAPI) -> None:
    """Keep the settings that enforce the route policies."""


def _enforcement_lost(app: FastAPI) -> None:
    """Take the enforcement off the settings of the production profile after their check."""
    settings = app.state.studio_runtime_settings
    object.__setattr__(settings, "deployment_profile", "production")
    object.__setattr__(settings, "enforce_route_policies", False)


def _settings_absent(app: FastAPI) -> None:
    """Take the settings off the application."""
    del app.state.studio_runtime_settings


@pytest.mark.parametrize(
    "change",
    [_enforced, _enforcement_lost, _settings_absent],
    ids=["enforced", "production-without-enforcement", "no-settings"],
)
def test_a_missing_principal_is_refused_where_policies_hold(
    change: Callable[[FastAPI], None], workspaces: Path
) -> None:
    """Enforced policies, the production profile or absent settings refuse a missing principal.

    Parameters
    ----------
    change : Callable[[FastAPI], None]
        What happens to the settings of the running application.
    workspaces : Path
        The folder that holds the projects.
    """
    app = _without_the_gateway(StudioRuntimeSettings(enforce_route_policies=True))
    change(app)
    with TestClient(app) as client:
        answers = [
            client.get("/api/project/list"),
            client.get("/api/project/load/Theirs"),
            client.post("/api/project/save", json={"name": "Mine", "state": {}}),
        ]
    for answer in answers:
        assert (answer.status_code, answer.json()) == (401, {"detail": "missing_principal"})


def test_the_production_profile_is_not_accepted_without_enforcement() -> None:
    """The settings refuse the state that the project routes guard against on their own."""
    with pytest.raises(ValueError, match="production profile requires route policy enforcement"):
        StudioRuntimeSettings(deployment_profile="production", enforce_route_policies=False)


@pytest.mark.parametrize(
    ("roles", "seen"),
    [("studio.editor", {"Mine"}), ("studio.admin", {"Mine", "Theirs"})],
    ids=["editor", "administrator"],
)
def test_an_authenticated_principal_acts_as_itself(
    roles: str, seen: set[str], workspaces: Path, tmp_path: Path
) -> None:
    """A principal is its own actor; only the admin role administers every workspace.

    Parameters
    ----------
    roles : str
        The principal's roles.
    seen : set[str]
        The workspaces that the principal sees.
    workspaces : Path
        The folder that holds the projects.
    tmp_path : Path
        Folder of the jobs and the audit log.
    """
    settings = StudioRuntimeSettings(
        enforce_route_policies=True,
        job_root_path=str(tmp_path / "jobs"),
        audit_log_path=str(tmp_path / "audit.jsonl"),
    )
    headers = {
        "sec-fetch-site": "none",
        "x-studio-principal": "operator-a",
        "x-studio-roles": roles,
    }
    with TestClient(create_app(settings), base_url="http://127.0.0.1", headers=headers) as client:
        saved = client.post("/api/project/save", json={"name": "Mine", "state": {}})
        assert saved.status_code == 200, saved.text
        assert _names(client) == seen
    assert _seen_by("operator-a") == {"Mine"}


def test_project_dataset_routes_refuse_missing_principal(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Enforce project ownership at each dataset handler even without gateway middleware.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Restricts the live context's project storage to this test.
    tmp_path : Path
        Discardable project directory for the real API context.
    """
    monkeypatch.setenv("SC_NEUROCORE_STUDIO_PROJECT_ROOT", str(tmp_path / "projects"))
    app = FastAPI()
    settings = StudioRuntimeSettings(enforce_route_policies=True)
    context = build_studio_api_context(app, settings)
    app.include_router(build_project_dataset_router(context))
    collection = "/api/project/example/datasets"
    dataset = f"{collection}/{('a' * 64)}"
    with TestClient(app) as client:
        responses = [
            client.get(collection),
            client.post(collection, json={"job_id": "sj_0123456789abcdef", "expected_revision": 1}),
            client.get(f"{dataset}/recording"),
            client.post(f"{dataset}/export", json={"expected_revision": 1, "format": "npy"}),
        ]
    for response in responses:
        assert (response.status_code, response.json()) == (401, {"detail": "missing_principal"})


def test_project_dataset_listing_requires_workspace_access(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Apply workspace access rules before listing an actor's attachments."""
    monkeypatch.setenv("SC_NEUROCORE_STUDIO_PROJECT_ROOT", str(tmp_path / "projects"))
    settings = StudioRuntimeSettings(
        enforce_route_policies=True,
        job_root_path=str(tmp_path / "jobs"),
        audit_log_path=str(tmp_path / "audit.jsonl"),
    )
    headers = {"sec-fetch-site": "none", "x-studio-principal": "workspace-owner"}
    with TestClient(create_app(settings), base_url="http://127.0.0.1", headers=headers) as client:
        created = client.post("/api/project/save", json={"name": "Owned session", "state": {}})
        assert created.status_code == 200, created.text
        route = "/api/project/Owned%20session/datasets"
        own_datasets = client.get(route)
        assert own_datasets.status_code == 200
        assert own_datasets.json() == []
        unrelated = {"x-studio-principal": "other-operator"}
        refused = client.get(route, headers=unrelated)
        missing = client.get("/api/project/Unknown%20session/datasets", headers=unrelated)
        assert refused.status_code == missing.status_code == 404
        assert refused.json() == missing.json()
