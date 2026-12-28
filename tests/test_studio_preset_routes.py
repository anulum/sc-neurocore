# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio preset route failure-contract tests

"""Exercise preset-flow validation through the public Studio API.

Every request here reaches the real curated presets. The routes also guard
action definitions the catalogue cannot hold, and those guards are not driven
with fabricated presets; ``test_every_curated_preset_action_is_well_formed``
holds the curated actions to the shape that keeps them unreachable:

- an action without a payload template, refused with 422 by the resolve,
  execute and execute-all routes and by the default flow;
- an action whose identifier is not a string, skipped by execute-all and
  the default flow;
- an action without a method, kept as ``None`` in the default-flow plan;
- an action whose endpoint the execute route cannot run, refused by it.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import pytest
from starlette.testclient import TestClient

from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.presets import PRESETS, get_preset_action, get_preset_actions

# The endpoints the preset execute route can run; every curated action names one of them.
EXECUTABLE_ENDPOINTS = frozenset(
    {"/api/adaptive-precision/auto-tune", "/api/adaptive-precision/formal-bundle"}
)


@pytest.fixture(scope="module")
def client() -> TestClient:
    """Return a client for the public Studio preset routes."""
    return TestClient(create_app(), base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"})


@pytest.fixture(scope="module")
def valid_plan(client: TestClient) -> dict[str, Any]:
    """Return the current public default-flow plan."""
    response = client.get("/api/presets/fpga_precision/default-flow/plan")
    assert response.status_code == 200
    return dict(response.json())


@pytest.fixture(scope="module")
def valid_contract(client: TestClient) -> dict[str, Any]:
    """Return the current public default-flow contract."""
    response = client.get("/api/presets/fpga_precision/default-flow/contract")
    assert response.status_code == 200
    return dict(response.json())


@pytest.fixture(scope="module")
def valid_run(client: TestClient) -> dict[str, Any]:
    """Return one completed public default-flow run."""
    response = client.post(
        "/api/presets/fpga_precision/default-flow/run",
        json={"action_overrides": {}},
    )
    assert response.status_code == 200
    return dict(response.json())


@pytest.mark.parametrize(
    "route",
    [
        "actions/execute-all",
        "default-flow/run",
        "default-flow/run-guarded",
        "default-flow/run-from-contract",
    ],
)
def test_unknown_action_override_never_runs_defaults(
    client: TestClient, valid_contract: dict[str, Any], route: str
) -> None:
    """Reject a mistyped action even with a verified plan, then apply the corrected setting."""
    endpoint = f"/api/presets/fpga_precision/{route}"
    request = {
        "default-flow/run-guarded": valid_contract["guarded_run_request_template"],
        "default-flow/run-from-contract": {"contract": valid_contract},
    }.get(route, {})
    target = {"target_error_percent": 7}
    typo = "auto_tune_adaptive_precisio"
    action = "auto_tune_adaptive_precision"
    refused = client.post(endpoint, json={**request, "action_overrides": {typo: target}})
    assert refused.status_code == 422
    assert refused.json() == {
        "detail": f"Unknown action IDs in action_overrides: '{typo}'. "
        f"Available action IDs: {action}, generate_adaptive_precision_formal_bundle."
    }

    invalid = client.post(endpoint, json={**request, "action_overrides": []})
    assert invalid.status_code == 422
    [field] = invalid.json()["detail"]
    assert field["loc"] == ["body", "action_overrides"]
    assert field["msg"] and field["type"]

    document = client.get("/openapi.json").json()
    operation = document["paths"]["/api/presets/{preset_id}/" + route]["post"]
    error = operation["responses"]["422"]["content"]["application/json"]["schema"]
    response = document["components"]["schemas"][error["$ref"].split("/")[-1]]
    alternatives = response["properties"]["detail"]["anyOf"]
    assert {"type": "string"} in alternatives
    [fields] = [choice for choice in alternatives if choice["type"] == "array"]
    assert fields["items"]["$ref"].endswith("/RequestValidationErrorItem")

    mixed = client.post(
        endpoint, json={**request, "action_overrides": {action: target, typo: target}}
    )
    assert mixed.status_code == 422
    assert mixed.json() == refused.json()

    bad_parameter = client.post(
        endpoint, json={**request, "action_overrides": {action: {"target_error_percen": 7}}}
    )
    assert bad_parameter.status_code == 422
    assert bad_parameter.json() == {"detail": "Invalid input"}

    omitted = {key: value for key, value in request.items() if key != "action_overrides"}
    implicit = client.post(endpoint, json=omitted)
    explicit = client.post(endpoint, json={**omitted, "action_overrides": {}})
    assert implicit.status_code == explicit.status_code == 200
    defaults = implicit.json()
    empty = explicit.json()
    for response in (defaults, empty):
        response.pop("execution_time_ms", None)
        assert response["executed_count"] == 2
        assert response["results"][0]["resolved_action"]["payload"]["target_error_percent"] == 6
    assert defaults == empty

    corrected = client.post(endpoint, json={**request, "action_overrides": {action: target}})
    assert corrected.status_code == 200
    tuning, bundle = corrected.json()["results"]
    assert tuning["action_id"] == action
    assert tuning["resolved_action"]["payload"]["target_error_percent"] == 7
    assert bundle["resolved_action"]["payload"]["target_error_percent"] == 6


@pytest.mark.parametrize(
    ("saved", "message"),
    [
        (
            {"auto_tune_adaptive_precisio": {"target_error_percent": 7}},
            "Unknown action IDs in action_overrides: 'auto_tune_adaptive_precisio'. "
            "Available action IDs: auto_tune_adaptive_precision, generate_adaptive_precision_formal_bundle.",
        ),
        ({"auto_tune_adaptive_precision": {"target_error_percent": 7}}, "Move action_overrides"),
        (["auto_tune_adaptive_precision"], "Move action_overrides"),
    ],
)
def test_saved_contract_cannot_hide_overrides(
    client: TestClient, valid_contract: dict[str, Any], saved: object, message: str
) -> None:
    """Refuse settings saved inside the plan template instead of the run request."""
    contract = deepcopy(valid_contract)
    contract["guarded_run_request_template"]["action_overrides"] = saved
    response = client.post(
        "/api/presets/fpga_precision/default-flow/run-from-contract", json={"contract": contract}
    )
    assert response.status_code == 422
    assert message in response.json()["detail"]


@pytest.mark.parametrize("route", ["actions/execute-all", "default-flow/run"])
def test_unknown_action_overrides_precede_payload_resolution(
    client: TestClient, route: str
) -> None:
    """Name every unknown action before resolving even the first invalid tuning target."""
    response = client.post(
        f"/api/presets/fpga_precision/{route}",
        json={
            "action_overrides": {
                "auto_tune_adaptive_precision": {"target_error_percent": 11},
                "tuning": {},
                "bundle": {},
            }
        },
    )
    assert response.status_code == 422
    assert response.json()["detail"] == (
        "Unknown action IDs in action_overrides: 'bundle', 'tuning'. "
        "Available action IDs: auto_tune_adaptive_precision, generate_adaptive_precision_formal_bundle."
    )


def test_unknown_action_override_on_preset_without_actions(client: TestClient) -> None:
    """Explain why a tuning override cannot apply to the threshold experiment."""
    response = client.post(
        "/api/presets/threshold/actions/execute-all",
        json={"action_overrides": {"auto_tune_adaptive_precision": {"target_error_percent": 7}}},
    )
    assert response.status_code == 422
    assert response.json()["detail"] == (
        "Unknown action IDs in action_overrides: 'auto_tune_adaptive_precision'. "
        "This preset has no executable actions."
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {"unknown": 1},
        {"target_error_percent": "not-a-number"},
    ],
)
def test_preset_action_resolve_rejects_invalid_overrides(
    client: TestClient,
    overrides: dict[str, Any],
) -> None:
    """Refuse action overrides which violate the preset request contract."""
    response = client.post(
        "/api/presets/fpga_precision/actions/auto_tune_adaptive_precision/resolve",
        json={"overrides": overrides},
    )

    assert response.status_code == 422
    assert response.json()["detail"] == "Invalid input"


@pytest.mark.parametrize(
    ("method", "route", "payload"),
    [
        ("get", "/api/presets/missing", None),
        ("get", "/api/presets/missing/actions", None),
        ("post", "/api/presets/missing/actions/action/resolve", {"overrides": {}}),
        ("post", "/api/presets/missing/actions/action/execute", {"overrides": {}}),
        ("post", "/api/presets/missing/actions/execute-all", {"action_overrides": {}}),
        ("post", "/api/presets/missing/default-flow/run", {"action_overrides": {}}),
        ("get", "/api/presets/missing/default-flow/plan", None),
        ("get", "/api/presets/missing/default-flow/contract", None),
        (
            "post",
            "/api/presets/missing/default-flow/verify",
            {
                "action_order": [],
                "template_fingerprints": {},
                "plan_fingerprint_sha256": None,
            },
        ),
        (
            "post",
            "/api/presets/missing/default-flow/run-guarded",
            {
                "action_order": [],
                "template_fingerprints": {},
                "plan_fingerprint_sha256": "0" * 64,
                "action_overrides": {},
            },
        ),
        (
            "post",
            "/api/presets/missing/default-flow/run-from-contract",
            {"contract": {}, "action_overrides": {}},
        ),
        ("post", "/api/presets/missing/default-flow/attest", {"run_result": {}}),
        (
            "post",
            "/api/presets/missing/default-flow/attest/verify",
            {"run_result": {}, "attestation": {}},
        ),
    ],
)
def test_preset_subroutes_reject_missing_preset(
    client: TestClient,
    method: str,
    route: str,
    payload: dict[str, Any] | None,
) -> None:
    """Identify the absent preset on both the lookup and the action routes."""
    response = client.get(route) if method == "get" else client.post(route, json=payload)

    assert response.status_code == 404
    assert response.json() == {"detail": "Preset 'missing' not found"}


@pytest.mark.parametrize("suffix", ["resolve", "execute"])
def test_preset_action_routes_reject_missing_action(
    client: TestClient,
    suffix: str,
) -> None:
    """Refuse an action name absent from the selected preset."""
    response = client.post(
        f"/api/presets/fpga_precision/actions/missing/{suffix}",
        json={"overrides": {}},
    )

    assert response.status_code == 404


def test_every_curated_preset_action_is_well_formed(client: TestClient) -> None:
    """Hold every curated action to the shape the action and flow routes rely on.

    The routes keep guards for an action without a string identifier, a method,
    a payload template or an endpoint the execute route can run. No curated
    preset can declare one, and this test keeps it that way: a malformed action
    added to the catalogue fails here before any route could meet it.
    """
    actions = [
        (str(preset["id"]), action)
        for preset in PRESETS
        for action in get_preset_actions(str(preset["id"]))
    ]

    routes = client.get("/openapi.json").json()["paths"]
    assert actions, "the catalogue declares at least one studio action"
    for preset_id, action in actions:
        assert isinstance(action["id"], str) and action["id"], (preset_id, action)
        assert action["method"] in {"GET", "POST"}, (preset_id, action)
        assert action["endpoint"] in EXECUTABLE_ENDPOINTS, (preset_id, action)
        assert isinstance(action["payload_template"], dict), (preset_id, action)
        assert get_preset_action(preset_id, action["id"]) == action
        method, path = action["method"], action["endpoint"]
        assert method.lower() in routes[path], (preset_id, action)
        result = client.request(method, path, json=action["payload_template"])
        assert result.status_code == 200, (preset_id, action, result.text)
        if path == "/api/adaptive-precision/auto-tune":
            assert result.json()["assignments"]
        else:
            assert result.json()["formal_manifest_json"]
    for preset in PRESETS:
        identifiers = [action["id"] for action in get_preset_actions(str(preset["id"]))]
        assert len(identifiers) == len(set(identifiers)), preset["id"]


def test_guarded_run_rejects_stale_plan(
    client: TestClient,
    valid_plan: dict[str, Any],
) -> None:
    """Refuse guarded execution when its bound plan is stale."""
    fingerprints = {
        row["action_id"]: row["template_fingerprint_sha256"] for row in valid_plan["actions"]
    }
    response = client.post(
        "/api/presets/fpga_precision/default-flow/run-guarded",
        json={
            "action_order": list(reversed(valid_plan["action_order"])),
            "template_fingerprints": fingerprints,
            "plan_fingerprint_sha256": valid_plan["plan_fingerprint_sha256"],
            "action_overrides": {},
        },
    )

    assert response.status_code == 422
    assert response.json()["detail"] == "Invalid input"


@pytest.mark.parametrize(
    "case",
    [
        "schema",
        "preset",
        "missing_guarded",
        "invalid_guarded",
        "invalid_fingerprint",
        "drift",
    ],
)
def test_run_from_contract_rejects_invalid_contract(
    client: TestClient,
    valid_contract: dict[str, Any],
    case: str,
) -> None:
    """Refuse a default-flow request carrying an invalid execution contract."""
    contract = deepcopy(valid_contract)
    guarded = contract["guarded_run_request_template"]
    if case == "schema":
        contract["schema_version"] = "unsupported"
    elif case == "preset":
        contract["preset_id"] = "other"
    elif case == "missing_guarded":
        contract.pop("guarded_run_request_template")
    elif case == "invalid_guarded":
        guarded["action_order"] = "invalid"
    elif case == "invalid_fingerprint":
        guarded["plan_fingerprint_sha256"] = 7
    else:
        guarded["plan_fingerprint_sha256"] = "0" * 64

    response = client.post(
        "/api/presets/fpga_precision/default-flow/run-from-contract",
        json={"contract": contract, "action_overrides": {}},
    )

    assert response.status_code == 422
    assert response.json()["detail"] == "Invalid input"


@pytest.mark.parametrize(
    "case",
    ["preset", "flow", "missing_manifest", "missing_fingerprint", "short_fingerprint"],
)
@pytest.mark.parametrize("suffix", ["attest", "attest/verify"])
def test_attestation_routes_reject_invalid_run_result(
    client: TestClient,
    valid_run: dict[str, Any],
    case: str,
    suffix: str,
) -> None:
    """Refuse to attest a payload which is not a valid run result."""
    run_result = deepcopy(valid_run)
    manifest = run_result["reproducibility_manifest"]
    if case == "preset":
        run_result["preset_id"] = "other"
    elif case == "flow":
        run_result["flow_id"] = "unsupported"
    elif case == "missing_manifest":
        run_result.pop("reproducibility_manifest")
    elif case == "missing_fingerprint":
        manifest["run_fingerprint_sha256"] = None
    else:
        manifest["run_fingerprint_sha256"] = "short"
    payload: dict[str, Any] = {"run_result": run_result}
    if suffix == "attest/verify":
        payload["attestation"] = {}

    response = client.post(
        f"/api/presets/fpga_precision/default-flow/{suffix}",
        json=payload,
    )

    assert response.status_code == 422
    assert response.json()["detail"] == "Invalid input"


def test_attestation_verify_reports_mismatched_attestation(
    client: TestClient,
    valid_run: dict[str, Any],
) -> None:
    """Report an attestation mismatch without claiming successful verification."""
    response = client.post(
        "/api/presets/fpga_precision/default-flow/attest/verify",
        json={"run_result": valid_run, "attestation": {}},
    )

    assert response.status_code == 200
    assert response.json()["verified"] is False
