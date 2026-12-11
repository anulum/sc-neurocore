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

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from sc_neurocore.studio.api.design import _project_access
from sc_neurocore.studio.api.project_datasets import build_project_dataset_router
from sc_neurocore.studio.api.runtime import build_studio_api_context
from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform.settings import StudioRuntimeSettings


def _request(principal: Any, settings: Any) -> Any:
    """Build the two attributes the helper reads from a request.

    Parameters
    ----------
    principal : object or None
        The authenticated principal, or None.
    settings : object or None
        The runtime settings on the application state, or None when absent.

    Returns
    -------
    object
        A stand-in with ``state.studio_principal`` and ``app.state``.
    """
    app_state = SimpleNamespace()
    if settings is not None:
        app_state.studio_runtime_settings = settings
    return SimpleNamespace(
        state=SimpleNamespace(studio_principal=principal), app=SimpleNamespace(state=app_state)
    )


def test_the_local_profile_acts_as_the_local_administrator() -> None:
    """Without route policies, the single local user administers every workspace."""
    request = _request(None, SimpleNamespace(enforce_route_policies=False))
    assert _project_access(request) == ("local", True)


@pytest.mark.parametrize(
    "settings",
    [
        SimpleNamespace(enforce_route_policies=True),
        SimpleNamespace(enforce_route_policies=False, deployment_profile="production"),
        None,
    ],
    ids=["enforced", "production-without-enforcement", "no-settings"],
)
def test_a_missing_principal_is_refused_where_policies_hold(settings: Any) -> None:
    """Enforced policies, the production profile or absent settings refuse a missing principal.

    Parameters
    ----------
    settings : object or None
        The runtime settings, or None.
    """
    with pytest.raises(HTTPException) as refused:
        _project_access(_request(None, settings))
    assert (refused.value.status_code, refused.value.detail) == (401, "missing_principal")


@pytest.mark.parametrize(
    ("roles", "admin"), [(frozenset(), False), (frozenset({"studio.admin"}), True)]
)
def test_an_authenticated_principal_acts_as_itself(roles: frozenset[str], admin: bool) -> None:
    """A principal is its own actor; only the admin role administers every workspace.

    Parameters
    ----------
    roles : frozenset of str
        The principal's roles.
    admin : bool
        Whether the principal administers every workspace.
    """
    principal = SimpleNamespace(principal_id="operator-a", roles=roles)
    request = _request(principal, SimpleNamespace(enforce_route_policies=True))
    assert _project_access(request) == ("operator-a", admin)


def test_project_dataset_routes_refuse_missing_principal(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Enforce project ownership at each dataset handler even without gateway middleware.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Restricts the live context's project storage to this test.
    tmp_path : pathlib.Path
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
