# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The fitting routes: a real fit, its replay, and every refusal

"""Fits run through the Studio application exactly as the browser sends them."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest

pytest.importorskip("fastapi")

from starlette.testclient import TestClient

from sc_neurocore.fitting import simulate
from sc_neurocore.neurons.universal_dsl import load_schema
from sc_neurocore.studio.api.fits import (
    MAX_SYNC_FIT_STEPS,
    FitRequest,
    estimated_fit_steps,
)
from sc_neurocore.studio.app import create_app

TRUTH = {"v_rest": -65.0, "tau_m": 10.0, "R": 1.0, "C": 1.0}


def _recording(name: str, level: float, rng: np.random.Generator) -> dict[str, Any]:
    current = [0.0] * 10 + [level] * 70
    trace = simulate(load_schema("lif"), "v", TRUTH, current)
    assert trace is not None
    return {
        "name": name,
        "current": current,
        "observed": [float(value) for value in trace + rng.normal(0.0, 0.2, len(current))],
    }


def _body(**overrides: Any) -> dict[str, Any]:
    rng = np.random.default_rng(11)
    body: dict[str, Any] = {
        "schema": load_schema("lif"),
        "observable": "v",
        "domains": [
            {"name": "v_rest", "low": -80.0, "high": -50.0},
            {"name": "tau_m", "low": 1.0, "high": 50.0, "scale": "log"},
        ],
        "fixed": {"R": 1.0, "C": 1.0},
        "train": [_recording("step +5", 5.0, rng), _recording("step -4", -4.0, rng)],
        "holdout": [_recording("step +8", 8.0, rng)],
        "seed": 2,
        "generations": 12,
        "population": 8,
    }
    body.update(overrides)
    return body


@pytest.fixture(scope="module")
def client() -> TestClient:
    """Provide the actual Studio API for parameter fitting and replay."""
    return TestClient(create_app(), base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"})


def test_a_fit_recovers_the_parameters_and_replays(client: TestClient) -> None:
    """Recover identifiable parameters and replay the accepted fitting result."""
    response = client.post("/api/fits", json=_body())
    assert response.status_code == 200
    result = response.json()
    assert result["identifiability"]["identifiable"] is True
    for name in ("v_rest", "tau_m"):
        error = result["uncertainty"]["standard_errors"][name]
        assert abs(result["fitted"][name] - TRUTH[name]) <= 4.0 * error, name
    assert result["holdout"][0]["recording"] == "step +8"

    replayed = client.post("/api/fits/replay", json={"result": result})
    assert replayed.status_code == 200
    assert replayed.json()["reproduced"] is True
    different = "0" * 64
    assert result["result_sha256"] != different
    unmatched = client.post(
        "/api/fits/replay", json={"result": {**result, "result_sha256": different}}
    )
    assert unmatched.status_code == 200, unmatched.text
    assert unmatched.json()["reproduced"] is False
    assert unmatched.json()["exported_sha256"] == different
    assert unmatched.json()["replayed_sha256"] == result["result_sha256"]


def test_a_fit_too_large_for_a_request_is_refused_with_its_estimate(client: TestClient) -> None:
    """Return the workload estimate when a fitting request exceeds its budget."""
    body = _body(generations=500, population=100)
    response = client.post("/api/fits", json=body)
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["reason"] == "fit_too_large"
    assert detail["max_steps"] == MAX_SYNC_FIT_STEPS
    assert detail["estimated_steps"] == estimated_fit_steps(FitRequest.model_validate(body))
    assert detail["estimated_steps"] > MAX_SYNC_FIT_STEPS


@pytest.mark.parametrize("route", ["/api/fits", "/api/fits/jobs"])
@pytest.mark.parametrize("place", ["domain", "fixed"])
def test_a_refusal_that_quotes_text_without_bytes_reaches_the_caller(
    client: TestClient, route: str, place: str
) -> None:
    """JSON carries half of a surrogate pair; the refusal shows it as its escape, and no job runs."""
    name = "gain\ud800"
    change: dict[str, Any] = (
        {"domains": [{"name": name, "low": 0.0, "high": 1.0}]}
        if place == "domain"
        else {"fixed": {name: 1.0}}
    )
    before = client.get("/api/studio/jobs").json()
    response = client.post(
        route, content=json.dumps(_body(**change)), headers={"Content-Type": "application/json"}
    )
    assert response.status_code == 422
    assert response.json()["detail"]["message"] == ("gain\\ud800 is not a parameter of the model")
    assert client.get("/api/studio/jobs").json() == before


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"holdout": []}, "at least one training and one hold-out recording"),
        ({"catalogue_model": "AdExNeuron"}, "not both and not neither"),
        ({"schema": None}, "not both and not neither"),
        ({"schema": None, "catalogue_model": "ATypeKNeuron"}, "has no canonical schema to fit"),
        ({"domains": [{"name": "gain", "low": 0.0, "high": 1.0}]}, "gain is not a parameter"),
    ],
)
def test_an_invalid_fit_is_refused_with_the_reason(
    client: TestClient, overrides: dict[str, Any], message: str
) -> None:
    """Retain the authored reason when the fitting request is invalid."""
    response = client.post("/api/fits", json=_body(**overrides))
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["reason"] == "invalid_fit"
    assert message in detail["message"]


@pytest.mark.parametrize(
    ("route", "reason"),
    [("/api/fits", "invalid_fit"), ("/api/fits/jobs", "invalid_laboratory_request")],
)
def test_fit_refuses_an_unrepresentable_parameter_in_the_exported_model(
    client: TestClient, route: str, reason: str
) -> None:
    """A fixed override cannot make a nonfinite source model replayable."""
    from sc_neurocore.studio.api.fits import MALFORMED_DOCUMENT

    body = _body(generations=2, population=4)
    body["schema"]["parameters"]["R"] = "unrepresentable-parameter"
    document = json.dumps(body).replace('"unrepresentable-parameter"', "1e309")
    before = client.get("/api/studio/jobs")
    assert before.status_code == 200, before.text
    response = client.post(route, content=document, headers={"Content-Type": "application/json"})
    assert response.status_code == 422, response.text
    assert response.json()["detail"] == {"reason": reason, "message": MALFORMED_DOCUMENT}
    after = client.get("/api/studio/jobs")
    assert after.status_code == 200, after.text
    assert after.json() == before.json()


def test_a_catalogue_model_is_fitted_through_its_canonical_schema(client: TestClient) -> None:
    """Recover the AdEx resting voltage from real catalogue-model traces."""
    schema = load_schema("adex")
    train_current = [0.0] * 5 + [200.0] * 20
    holdout_current = [0.0] * 5 + [-100.0] * 20
    train = simulate(schema, "v", {"v_rest": -67.0}, train_current)
    holdout = simulate(schema, "v", {"v_rest": -67.0}, holdout_current)
    assert train is not None and holdout is not None
    response = client.post(
        "/api/fits",
        json=_body(
            schema=None,
            catalogue_model="AdExNeuron",
            domains=[{"name": "v_rest", "low": -70.0, "high": -60.0}],
            fixed={},
            train=[{"name": "step +200", "current": train_current, "observed": train.tolist()}],
            holdout=[
                {"name": "step -100", "current": holdout_current, "observed": holdout.tolist()}
            ],
        ),
    )
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["problem"]["schema"] == schema
    assert result["fitted"]["v_rest"] == pytest.approx(-67.0, abs=0.05)
    assert result["holdout"][0]["rmse"] < 0.05


def test_a_result_that_is_not_a_fit_cannot_be_replayed(client: TestClient) -> None:
    """Refuse replay input which does not carry a valid fitting result."""
    response = client.post("/api/fits/replay", json={"result": {"problem": {}}})
    assert response.status_code == 422
    assert response.json()["detail"]["message"].startswith("the result cannot be replayed")


@pytest.fixture(scope="module")
def replayable_fit(client: TestClient) -> dict[str, Any]:
    """Obtain the replay document from an actual completed fit."""
    response = client.post("/api/fits", json=_body(generations=2, population=4))
    assert response.status_code == 200, response.text
    result: dict[str, Any] = response.json()
    return result


@pytest.mark.parametrize("route", ["/api/fits/replay", "/api/fits/replay/jobs"])
@pytest.mark.parametrize("digest", [{}, {"result_sha256": 123}, {"result_sha256": "short"}])
def test_replay_without_a_comparable_digest_is_refused(
    client: TestClient, replayable_fit: dict[str, Any], route: str, digest: dict[str, Any]
) -> None:
    """Keep incomplete exports out of the fitting worker and explain the refusal."""
    before = client.get("/api/studio/jobs")
    assert before.status_code == 200, before.text
    result = {key: value for key, value in replayable_fit.items() if key != "result_sha256"}
    response = client.post(route, json={"result": {**result, **digest}})
    assert response.status_code == 422, response.text
    prefix = "the result cannot be replayed: " if route == "/api/fits/replay" else ""
    assert response.json()["detail"]["message"] == (
        prefix + "fit replay requires the exported result_sha256 as a lowercase SHA-256 digest"
    )
    after = client.get("/api/studio/jobs")
    assert after.status_code == 200, after.text
    assert after.json() == before.json()


def _exported_problem() -> dict[str, Any]:
    """Return a complete exported fit problem, the part a replay reads first."""
    from sc_neurocore.studio.api.fits import fit_problem

    return fit_problem(FitRequest.model_validate(_body())).to_public_dict()


@pytest.mark.parametrize(
    "result",
    [
        pytest.param({}, id="problem-missing"),
        pytest.param({"problem": 5, "provenance": {}}, id="problem-integer"),
        pytest.param({"problem": "lif", "provenance": {}}, id="problem-string"),
        pytest.param("exported", id="provenance-missing"),
        pytest.param("provenance-list", id="provenance-list"),
    ],
)
def test_a_malformed_replay_names_no_key_or_python_type(client: TestClient, result: Any) -> None:
    """Structural faults are refused with one sentence; the server never errors."""
    from sc_neurocore.studio.api.fits import MALFORMED_DOCUMENT

    if result == "exported":
        result = {"problem": _exported_problem()}
    elif result == "provenance-list":
        result = {"problem": _exported_problem(), "provenance": []}
    response = client.post("/api/fits/replay", json={"result": result})
    assert response.status_code == 422
    assert response.json()["detail"] == {
        "reason": "invalid_fit",
        "message": f"the result cannot be replayed: {MALFORMED_DOCUMENT}",
    }
    for leaked in ("'problem'", "'provenance'", "int", "str", "list", "attribute"):
        assert leaked not in response.text


def test_refusal_message_keeps_authored_reasons_and_hides_structural_faults() -> None:
    """Only explicitly marked laboratory messages are caller-facing."""
    from sc_neurocore.fitting.refusals import LaboratoryRefusal
    from sc_neurocore.studio.api.fits import MALFORMED_DOCUMENT, refusal_message

    assert (
        refusal_message(LaboratoryRefusal("gain is not a parameter")) == "gain is not a parameter"
    )
    for fault in (
        ValueError("gain is not a parameter"),
        KeyError("secret_key"),
        IndexError("list index out of range"),
        TypeError("'int' object is not subscriptable"),
        AttributeError("'int' object has no attribute 'get'"),
    ):
        assert refusal_message(fault) == MALFORMED_DOCUMENT


@pytest.mark.parametrize("route", ["/api/fits/replay", "/api/fits/replay/jobs"])
@pytest.mark.parametrize("fault", ["bound", "current", "generations"])
def test_replay_hides_generated_conversion_and_validation_text(
    client: TestClient, route: str, fault: str
) -> None:
    """Real HTTP replay refuses malformed exported values without echoing conversions."""
    from sc_neurocore.studio.api.fits import MALFORMED_DOCUMENT

    problem = _exported_problem()
    provenance: dict[str, Any] = {"generations": 1, "population": 4}
    if fault == "bound":
        problem["domains"][0]["low"] = "caller-text-xyz"
    elif fault == "current":
        problem["train"][0]["current"] = ["caller-text-xyz"]
    else:
        provenance["generations"] = "caller-text-xyz"
    response = client.post(route, json={"result": {"problem": problem, "provenance": provenance}})
    assert response.status_code == 422
    prefix = "the result cannot be replayed: " if route == "/api/fits/replay" else ""
    assert response.json()["detail"]["message"] == prefix + MALFORMED_DOCUMENT
    for phrase in (
        "caller-text-xyz",
        "could not convert",
        "invalid literal",
        "object has no attribute",
        "is not subscriptable",
        "validation error",
        "errors.pydantic.dev",
    ):
        assert phrase not in response.text
