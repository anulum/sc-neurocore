# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio adaptive-precision route tests

"""Exercise adaptive-precision success and validation through Studio routes."""

from __future__ import annotations

import pytest
from starlette.testclient import TestClient

from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.presets import PRESETS, get_preset_actions


@pytest.fixture
def client() -> TestClient:
    """Return a client for adaptive-precision Studio routes."""
    return TestClient(create_app(), base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"})


def test_adaptive_precision_auto_tune_route(client: TestClient) -> None:
    """Return the declared adaptive-precision plan through the public HTTP route."""
    response = client.post(
        "/api/adaptive-precision/auto-tune",
        json={"layer_weights": [[0.1, 0.2, 0.4]]},
    )

    assert response.status_code == 200
    assert response.json()["schema"] == "sc-neurocore.adaptive_precision_plan.v1"


@pytest.mark.parametrize("layer", [[], ["nan"]])
def test_adaptive_precision_rejects_invalid_layer_weights(
    client: TestClient,
    layer: list[object],
) -> None:
    """Refuse invalid layer weights with the shared input-error response."""
    response = client.post(
        "/api/adaptive-precision/auto-tune",
        json={"layer_weights": [layer]},
    )

    assert response.status_code == 422
    assert response.json()["detail"] == "Invalid input"


@pytest.mark.parametrize(
    ("preset_id", "action_id"),
    [
        (preset["id"], action["id"])
        for preset in PRESETS
        for action in get_preset_actions(str(preset["id"]))
    ],
)
def test_every_curated_preset_action_executes_through_its_route(
    client: TestClient, preset_id: str, action_id: str
) -> None:
    """Every action a curated preset offers runs through the public execute route.

    The route refuses an action whose endpoint it cannot run. No curated
    action is such a one, so that refusal guards against a future catalogue
    edit, and this test is what notices one: an action added with an endpoint
    the route cannot run fails here.
    """
    declared = next(action for action in get_preset_actions(preset_id) if action["id"] == action_id)

    response = client.post(
        f"/api/presets/{preset_id}/actions/{action_id}/execute",
        json={"overrides": {}},
    )

    assert response.status_code == 200, response.text
    resolved = response.json()["resolved_action"]
    assert (resolved["preset_id"], resolved["action_id"]) == (preset_id, action_id)
    assert (resolved["method"], resolved["endpoint"]) == (declared["method"], declared["endpoint"])
    assert response.json()["result"]


@pytest.mark.parametrize("route", ["auto-tune", "formal-bundle"])
def test_precision_route_refuses_unreachable_target(client: TestClient, route: str) -> None:
    """Both routes report the closest reachable target for the actual hardware limits."""
    response = client.post(
        f"/api/adaptive-precision/{route}",
        json={"layer_weights": [[1]], "target_error_percent": 0.1},
    )
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["code"] == "precision_target_unreachable"
    assert detail["target_error_percent"] == pytest.approx(0.1)
    assert detail["nearest_achievable_target_percent"] == pytest.approx(2.1228, abs=0.001)


@pytest.mark.parametrize("route", ["auto-tune", "formal-bundle"])
def test_precision_objective_contract(client: TestClient, route: str) -> None:
    """Accept only the documented objective and reject unrecognised request fields."""
    path = f"/api/adaptive-precision/{route}"
    body = {"layer_weights": [[1]], "objective": "minimal_luts_under_error_target"}
    assert client.post(path, json=body).status_code == 200
    refused = client.post(path, json={**body, "objective": "minimize_latency"})
    assert refused.status_code == 422
    detail = refused.json()["detail"][0]
    assert detail["loc"][-1] == "objective"
    assert "minimal_luts_under_error_target" in detail["msg"]
    assert client.post(path, json={**body, "unknown_cost": 1}).status_code == 422


def test_shipped_precision_preset_plan_seals_same_feasible_bounds(client: TestClient) -> None:
    """Both configured actions agree on the achieved maximum for the preset's six weights."""
    endpoint = "/api/presets/fpga_precision/actions/execute-all"
    response = client.post(endpoint, json={"action_overrides": {}})
    assert response.status_code == 200
    plan, bundle = [item["result"] for item in response.json()["results"]]
    maximum = max(row["total_error_bound"] for row in plan["assignments"])
    assert maximum <= plan["api_surface"]["target_error_fraction"] / len(plan["assignments"]) ** 0.5
    claim = bundle["bundle_manifest"]["formal_claim"]
    assert claim["max_total_error_bound"] == maximum
    assert claim["formal_proof_passed"] is False
    refused = client.post(
        endpoint,
        json={"action_overrides": {"auto_tune_adaptive_precision": {"target_error_percent": 0.1}}},
    )
    assert refused.status_code == 422
    assert refused.json()["detail"]["code"] == "precision_target_unreachable"


@pytest.mark.parametrize(("count", "cap"), [(2, 2048), (3, 32768)])
def test_replaying_nearest_target_is_feasible(client: TestClient, count: int, cap: int) -> None:
    """The reported percentage survives percentage conversion and per-row allocation."""
    path = "/api/adaptive-precision/auto-tune"
    request = {"layer_weights": [[1.0] * count], "max_length": cap, "target_error_percent": 0.1}
    refused = client.post(path, json=request)
    assert refused.status_code == 422
    nearest = refused.json()["detail"]["nearest_achievable_target_percent"]
    accepted = client.post(path, json={**request, "target_error_percent": nearest})
    assert accepted.status_code == 200
    assert accepted.json()["max_total_error_bound"] <= nearest / 100 / count**0.5


@pytest.mark.parametrize(
    "action", ["auto_tune_adaptive_precision", "generate_adaptive_precision_formal_bundle"]
)
def test_preset_resolves_real_json_numbers_and_observes_route_limits(
    client: TestClient, action: str
) -> None:
    """Keep the resolved action stable for equivalent JSON numbers and enforce endpoint bounds."""
    path = f"/api/presets/fpga_precision/actions/{action}"
    for operation in ["resolve", "execute"]:
        url = f"{path}/{operation}"
        integer = client.post(url, json={"overrides": {"target_error_percent": 7}})
        decimal = client.post(url, json={"overrides": {"target_error_percent": 7.0}})
        assert integer.status_code == decimal.status_code == 200
        assert integer.content == decimal.content
        assert (
            client.post(url, json={"overrides": {"target_error_percent": 11.0}}).status_code == 422
        )


def test_preset_override_keeps_the_type_of_the_value_it_replaces(client: TestClient) -> None:
    """A preset that names its layers refuses an override that drops the names.

    The endpoint itself accepts ``null`` for the names, so only the comparison with the
    preset's own value refuses it.
    """
    weights = {"layer_weights": [[0.3, 0.7]], "layer_names": None}
    assert client.post("/api/adaptive-precision/auto-tune", json=weights).status_code == 200
    url = "/api/presets/fpga_precision/actions/auto_tune_adaptive_precision/resolve"
    renamed = client.post(url, json={"overrides": {"layer_names": ["first", "second"]}})
    assert renamed.status_code == 200
    assert renamed.json()["payload"]["layer_names"] == ["first", "second"]
    assert client.post(url, json={"overrides": {"layer_names": None}}).status_code == 422


def test_batch_and_default_flow_use_the_same_preset_limits(client: TestClient) -> None:
    """Batch execution and fingerprinted flows also refuse an out-of-contract target."""
    overrides = {"auto_tune_adaptive_precision": {"target_error_percent": 11.0}}
    for operation in ["actions/execute-all", "default-flow/run"]:
        response = client.post(
            f"/api/presets/fpga_precision/{operation}", json={"action_overrides": overrides}
        )
        assert response.status_code == 422


def test_out_of_range_network_floor_can_be_lowered_with_a_longer_stream(client: TestClient) -> None:
    """The HTTP refusal describes an actionable resource change for a floor above ten percent."""
    path = "/api/adaptive-precision/auto-tune"
    request = {"layer_weights": [[1.0] * 23], "target_error_percent": 10.0}
    refusal = client.post(path, json=request)
    assert refusal.status_code == 422
    detail = refusal.json()["detail"]
    assert detail["nearest_achievable_target_percent"] > 10
    assert "max_length" in detail["message"] and "max_bits" in detail["message"]
    admitted = client.post(path, json={**request, "max_length": 8192})
    assert admitted.status_code == 200
    assert len(admitted.json()["assignments"]) == 23
