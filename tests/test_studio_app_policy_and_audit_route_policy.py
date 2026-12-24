# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Focused free-test suite (route_policy) from former test_studio_app_policy_and_audit.py

"""Verify route-policy authorization and audit outcomes through real HTTP requests."""

from __future__ import annotations

import pytest

from tests.studio_settings_support import (
    StudioRuntimeSettings,
    TestClient,
    create_app,
)


def test_studio_app_route_policy_enforcement_allows_public_route() -> None:
    """Serve a registered public route while policy enforcement is enabled."""
    app = create_app(runtime_settings=StudioRuntimeSettings(enforce_route_policies=True))
    client = TestClient(app, base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"})

    response = client.get("/api/health")

    assert response.status_code == 200


def test_studio_app_route_policy_enforcement_rejects_unclassified_route() -> None:
    """Refuse a request whose route has no declared policy."""
    app = create_app(runtime_settings=StudioRuntimeSettings(enforce_route_policies=True))
    client = TestClient(app, base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"})

    response = client.get("/api/unclassified")

    assert response.status_code == 403
    assert response.json()["detail"] == "unclassified_route"


def test_studio_app_route_policy_enforcement_rejects_missing_principal() -> None:
    """Require a principal before handling an authenticated route."""
    app = create_app(runtime_settings=StudioRuntimeSettings(enforce_route_policies=True))
    client = TestClient(app, base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"})

    response = client.post("/api/simulate", json={})

    assert response.status_code == 401
    assert response.json()["detail"] == "missing_principal"


def test_studio_app_route_policy_enforcement_allows_authenticated_principal() -> None:
    """Pass a supplied principal into protected request handling."""
    app = create_app(runtime_settings=StudioRuntimeSettings(enforce_route_policies=True))
    client = TestClient(app, base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"})

    response = client.post(
        "/api/simulate",
        headers={"x-studio-principal": "operator-1", "x-studio-roles": "studio.viewer"},
        json={},
    )

    assert response.status_code != 401


def test_studio_app_route_policy_enforcement_rejects_missing_admin_role() -> None:
    """Refuse administrator operations for a principal without the admin role."""
    app = create_app(runtime_settings=StudioRuntimeSettings(enforce_route_policies=True))
    client = TestClient(app, base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"})

    response = client.post(
        "/api/synth/run",
        headers={"x-studio-principal": "operator-1", "x-studio-roles": "studio.viewer"},
        json={"verilog": "module top; endmodule", "target": "ice40"},
    )

    assert response.status_code == 403
    assert response.json()["detail"] == "missing_admin_role"


def test_studio_terminal_route_policy_rejects_missing_admin_role() -> None:
    """Apply the administrator policy before a synthesis terminal request runs."""
    app = create_app(runtime_settings=StudioRuntimeSettings(enforce_route_policies=True))
    client = TestClient(app, base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"})

    response = client.post(
        "/api/synth/terminal",
        headers={"x-studio-principal": "operator-1", "x-studio-roles": "studio.viewer"},
        json={
            "compile_traceability": {},
            "cosim_parity": {},
            "target": "ecp5",
            "verilog": "module top; endmodule",
        },
    )

    assert response.status_code == 403
    assert response.json()["detail"] == "missing_admin_role"


@pytest.mark.parametrize(
    "path", ["/api/studio/operator/status", "/api/studio/audit/export", "/api/studio/jobs"]
)
@pytest.mark.parametrize("roles", [None, "studio.viewer"])
def test_a_line_break_behind_a_path_opens_no_administrator_route(
    path: str, roles: str | None
) -> None:
    """Refuse the path with an encoded line break behind it like the path itself.

    Starlette before 1.11.1 takes such a path for the route, so a service that compares paths
    letter by letter would serve it unchecked. The policy belongs to the route that was matched.
    """
    app = create_app(runtime_settings=StudioRuntimeSettings(enforce_route_policies=True))
    client = TestClient(app, base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"})
    caller = {} if roles is None else {"x-studio-principal": "operator-1", "x-studio-roles": roles}

    plain = client.get(path, headers=caller)
    broken = client.get(f"{path}%0A", headers=caller)

    assert (plain.status_code, plain.json()["detail"]) == (
        (401, "missing_principal") if roles is None else (403, "missing_admin_role")
    )
    assert broken.status_code in {plain.status_code, 403}
    assert broken.json()["detail"] in {plain.json()["detail"], "unclassified_route"}
