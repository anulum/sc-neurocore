# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio request-validation HTTP regressions

"""Exercise JSON rendering of rejected requests through real Studio routes."""

from __future__ import annotations

import json
from collections.abc import Iterator

import pytest
from starlette.testclient import TestClient

from sc_neurocore.studio.app import create_app


@pytest.fixture(scope="module")
def client() -> Iterator[TestClient]:
    """Provide the actual Studio app with server exceptions exposed to tests."""
    with TestClient(
        create_app(), base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}
    ) as connection:
        yield connection


@pytest.mark.parametrize(
    ("route", "payload"),
    [
        ("/api/studio/auth/login", {"username": "operator", "password": "\ud800"}),
        ("/api/studio/identity/browser-users/operator/password", {"password": "\udfff"}),
        (
            "/api/studio/identity/browser-users",
            {
                "username": "analyst",
                "principal_id": "analyst",
                "roles": ["studio.viewer"],
                "password": "\ud800",
            },
        ),
        ("/api/models/simulate", {"model_name": {"\ud800": ["\udfff", "váhy 🧠"]}}),
    ],
)
def test_unpaired_unicode_in_rejected_requests_remains_422(
    client: TestClient, route: str, payload: dict[str, object]
) -> None:
    """Malformed Unicode receives field errors without failing response encoding."""
    response = client.post(
        route,
        content=json.dumps(payload, ensure_ascii=True).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )

    assert response.status_code == 422
    assert isinstance(response.json()["detail"], list)
    assert response.json()["detail"]
    assert "UnicodeEncodeError" not in response.text
    assert "surrogates not allowed" not in response.text
    if route.startswith("/api/studio/"):
        assert all("input" not in item and "ctx" not in item for item in response.json()["detail"])
    else:
        assert "\\\\ud" in response.text


@pytest.mark.parametrize("mark", ["%0A", "%09", "%0D"])
@pytest.mark.parametrize("place", ["oper{}ator", "{}operator", "operator{}"])
def test_identity_routes_hide_input_for_every_path_that_reaches_them(
    client: TestClient, mark: str, place: str
) -> None:
    """A line break or a tab in the name of a user does not bring the rejected input back."""
    response = client.post(
        f"/api/studio/identity/browser-users/{place.format(mark)}/password",
        json={"password": {"nested": "correct horse"}, "note": "battery staple"},
    )

    assert response.status_code == 422
    assert response.json()["detail"]
    assert all("input" not in item and "ctx" not in item for item in response.json()["detail"])
    assert "correct horse" not in response.text
    assert "battery staple" not in response.text


@pytest.mark.parametrize("mark", ["%0A", "%09", "%0D"])
@pytest.mark.parametrize("path", ["/api/studio/auth{}/login", "/api/studio/auth/login{}"])
def test_a_line_break_or_a_tab_in_the_name_of_a_route_reaches_no_route(
    client: TestClient, mark: str, path: str
) -> None:
    """The router takes the path as it was sent, so such a request is not a login."""
    response = client.post(path.format(mark), json={"username": "operator"})

    assert response.status_code in {404, 405}
    assert "operator" not in response.text


def test_validation_preserves_valid_unicode_and_nested_values(client: TestClient) -> None:
    """Normal Unicode and nested JSON values retain their field-error input."""
    value = {"váhy 🧠": ["neurón", 1, True, None]}
    response = client.post("/api/models/simulate", json={"model_name": value})

    assert response.status_code == 422
    errors = response.json()["detail"]
    assert any(error["input"] == value for error in errors)


def test_nested_credential_fields_are_redacted_outside_identity_routes(client: TestClient) -> None:
    """Invalid ordinary requests retain field errors without echoing nested secret values."""
    response = client.post(
        "/api/models/simulate",
        json={
            "model_name": {
                "nested": [{"token": "private-token-marker", "password": "private-password-marker"}]
            }
        },
    )
    assert response.status_code == 422
    assert "private-token-marker" not in response.text
    assert "private-password-marker" not in response.text
    assert "[REDACTED_SECRET]" in response.text


@pytest.mark.parametrize("number", ["NaN", "Infinity", "-Infinity"])
def test_nonfinite_validation_input_stays_json(client: TestClient, number: str) -> None:
    """The existing non-finite rendering contract remains a structured rejection."""
    response = client.post(
        "/api/models/simulate",
        content='{"model_name":"AdaptiveThresholdIFNeuron","dt":' + number + "}",
        headers={"Content-Type": "application/json"},
    )

    assert response.status_code == 422
    errors = response.json()["detail"]
    assert any(error["loc"][-1] == "dt" and isinstance(error["input"], str) for error in errors)


def test_refusals_of_the_router_keep_their_status_and_headers(client: TestClient) -> None:
    """A path that does not exist and a method that is not offered are answered as FastAPI does."""
    missing = client.get("/api/no-such-route")
    assert (missing.status_code, missing.json()) == (404, {"detail": "Not Found"})
    refused = client.put("/api/fits/replay", json={})
    assert (refused.status_code, refused.json()) == (405, {"detail": "Method Not Allowed"})
    assert refused.headers["allow"] == "POST"
