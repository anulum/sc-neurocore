# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Reasons of refused Studio analysis jobs

"""A job route answers what the direct route of the analysis would refuse, with its reason."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from starlette.testclient import TestClient

from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform import StudioRuntimeSettings
from sc_neurocore.studio.platform.jobs import StudioJobManager
from sc_neurocore.studio.platform.jobs_models import StudioJobRecord
from sc_neurocore.studio.platform.jobs_worker_refusals import (
    ANALYSIS_INPUT_REFUSED,
    ANALYSIS_RUN_FAILED,
    HEATMAP_INCOMPLETE_MESSAGE,
)
from tests.test_studio_analysis_jobs import _poll_job_completed

Axis = tuple[str, float, float, int]
ROUTES = {
    "bifurcation": "/api/bifurcation",
    "fi_curve": "/api/fi-curve",
    "frequency_response": "/api/freq-response",
    "heatmap": "/api/heatmap",
    "sensitivity": "/api/sensitivity",
    "simulate": "/api/simulate",
}
DECAY: dict[str, Any] = {
    "equations": ["dv/dt = -v/tau + I"],
    "params": {"tau": 10.0},
    "current": 1.0,
    "duration": 5.0,
    "dt": 0.1,
}
ADEX: dict[str, Any] = {"model_name": "AdExNeuron", "duration": 5.0, "dt": 0.1, "current": 10.0}
MAP: dict[str, Any] = {
    "model_name": "AiharaMapNeuron",
    "params": {"alpha": 1.0},
    "duration": 20.0,
    "dt": 0.1,
    "current": 0.2,
}
CURVE = {"i_min": 0.0, "i_max": 5.0, "i_steps": 4}
CONSTRUCTOR = "model constructor rejected the supplied parameters"
UNKNOWN_SYMBOL = "the equation reads an unavailable symbol"


def _sweep(name: str, low: float, high: float) -> dict[str, Any]:
    """Return the axis of a bifurcation sweep over five values."""
    return {"sweep_param": name, "sweep_min": low, "sweep_max": high, "sweep_steps": 5}


def _grid(x: Axis, y: Axis) -> dict[str, Any]:
    """Return the two axes of a heatmap."""
    return {
        "param_x": x[0],
        "x_min": x[1],
        "x_max": x[2],
        "x_steps": x[3],
        "param_y": y[0],
        "y_min": y[1],
        "y_max": y[2],
        "y_steps": y[3],
    }


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    """Run the actual Studio with its own job ledger."""
    with TestClient(
        create_app(StudioRuntimeSettings(job_root_path=str(tmp_path / "jobs"))),
        base_url="http://127.0.0.1",
        headers={"sec-fetch-site": "none"},
    ) as studio:
        yield studio


def _reason(answer: Any) -> dict[str, Any]:
    """Return the model, the field and the reason that a direct route gives."""
    detail = answer["detail"]
    if isinstance(detail, str):
        return {"reason": detail}
    if isinstance(detail, list):
        (error,) = detail
        field = ".".join(error["loc"][1:])
        reason = error["msg"].removeprefix("Value error, ")
        return {**({"field": field} if field else {}), "reason": reason}
    if detail["error"] == "model_simulation_failed":
        return {"model": detail["model"], "reason": detail["diagnostic"]}
    return {name: detail[name] for name in ("model", "field", "reason")}


@pytest.mark.parametrize(
    ("analysis", "payload", "expected"),
    [
        ("bifurcation", {**MAP, **_sweep("k", 0.14, 1.0)}, CONSTRUCTOR),
        ("bifurcation", {**ADEX, **_sweep("nope", 0.0, 1.0)}, "unknown parameter"),
        (
            "bifurcation",
            {**ADEX, "params": {"nope": 1.0}, **_sweep("a", 1, 2)},
            "unknown parameter",
        ),
        ("bifurcation", {**ADEX, "model_name": "None", **_sweep("a", 1, 2)}, "unknown model"),
        ("bifurcation", {**DECAY, **_sweep("tau", -1.0, 1.0)}, "the equation divides by zero"),
        (
            "bifurcation",
            {**DECAY, "variable": "q", **_sweep("tau", 1.0, 2.0)},
            "'q' is not a state trace of this run, which records v",
        ),
        (
            "bifurcation",
            {**DECAY, "equations": ["dv/dt = -v/("], **_sweep("tau", 1.0, 2.0)},
            "Invalid equation syntax: '-v/('",
        ),
        (
            "bifurcation",
            {**DECAY, **_sweep("tau", 1.0, 1.0)},
            "sweep axis bounds must differ: equal minimum and maximum would run every point of "
            "the sweep axis on one parameter value",
        ),
        ("fi_curve", {**ADEX, "params": {"nope": 1.0}, **CURVE}, "unknown parameter"),
        ("fi_curve", {**DECAY, "equations": ["dv/dt = zz*v"], **CURVE}, UNKNOWN_SYMBOL),
        (
            "fi_curve",
            {**ADEX, "model_name": "IntegerQIFNeuron", "dt": 1.0, **CURVE},
            "integer-drive model requires integral current samples; protocol 'constant' with "
            "current 1.6666666666666667 produces fractional samples",
        ),
        ("frequency_response", {**ADEX, "params": {"nope": 1.0}}, "unknown parameter"),
        ("frequency_response", {**DECAY, "threshold": "v > zz"}, UNKNOWN_SYMBOL),
        (
            "frequency_response",
            {**DECAY, "freq_min": 20.0, "freq_max": 10.0},
            "freq_max must be at least freq_min",
        ),
        ("sensitivity", {**ADEX, "params": {"nope": 1.0}}, "unknown parameter"),
        ("sensitivity", {**DECAY, "threshold": "v > zz"}, UNKNOWN_SYMBOL),
        ("simulate", {**DECAY, "equations": ["dv/dt = zz*v"]}, UNKNOWN_SYMBOL),
        (
            "simulate",
            {**DECAY, "protocol": "nope"},
            "Input should be 'constant', 'step', 'ramp', 'pulse' or 'sine'",
        ),
    ],
)
def test_a_job_is_refused_with_the_reason_of_the_direct_route(
    client: TestClient, analysis: str, payload: dict[str, Any], expected: str
) -> None:
    """Both routes name the same reason, and the refused job is never stored."""
    direct = client.post(ROUTES[analysis], json=payload)
    assert direct.status_code == 422, direct.text
    refused = client.post("/api/analysis/jobs", json={"analysis": analysis, "payload": payload})
    assert refused.status_code == 422, refused.text
    assert refused.json()["detail"] == {
        "error": "invalid_analysis_payload",
        **_reason(direct.json()),
    }
    assert refused.json()["detail"]["reason"] == expected
    assert client.get("/api/studio/jobs").json()["jobs"] == []


def test_a_model_simulation_is_refused_by_both_routes_alike(client: TestClient) -> None:
    """A constructor that refuses its parameters ends no job without a reason."""
    payload = {"name": "AiharaMapNeuron", "params": {"k": 1.0}, "duration": 5.0}
    direct = client.post("/api/models/simulate", json=payload)
    refused = client.post("/api/analysis/jobs", json={"analysis": "simulate", "payload": payload})
    assert (direct.status_code, refused.status_code) == (422, 422)
    assert refused.json()["detail"] == {
        "error": "invalid_analysis_payload",
        "model": "AiharaMapNeuron",
        "field": "constructor",
        "reason": CONSTRUCTOR,
    }
    assert _reason(direct.json()) == _reason(refused.json())


@pytest.mark.parametrize(
    ("x", "y"),
    [
        (("tau", 2.0, 0.0, 5), ("g", 1.0, 2.0, 3)),
        (("g", 1.0, 2.0, 3), ("tau", 2.0, 0.0, 5)),
        (("tau", -1.0, 1.0, 3), ("g", 1.0, 2.0, 4)),
        (("tau", 0.0, 1.0, 3), ("g", 1.0, 2.0, 3)),
        (("h", 0.0, 1.0, 3), ("g", 1.0, 2.0, 3)),
    ],
    ids=["last of the longer x", "last of the longer y", "middle", "first", "beside the axes"],
)
def test_a_heatmap_with_one_impossible_value_is_refused(
    client: TestClient, x: Axis, y: Axis
) -> None:
    """Every value of both axes is tried, wherever the impossible one lies."""
    payload = {
        **DECAY,
        "equations": ["dv/dt = -g*h*v/tau + I"],
        "params": {"tau": 0.0, "h": 1.0},
        **_grid(x, y),
    }
    refused = client.post("/api/analysis/jobs", json={"analysis": "heatmap", "payload": payload})
    assert refused.status_code == 422, refused.text
    assert refused.json()["detail"] == {
        "error": "invalid_analysis_payload",
        "model": "ode",
        "reason": "the equation divides by zero",
    }


@pytest.mark.parametrize(
    ("x", "y", "reason"),
    [
        (("tau", 1.0, 2.0, 3), ("tau", 1.0, 2.0, 3), "Choose two distinct heatmap parameters."),
        (
            ("tau", -1e308, 1e308, 3),
            ("g", 1.0, 2.0, 3),
            "Heatmap axes must contain only finite values.",
        ),
    ],
)
def test_impossible_axes_of_a_heatmap_are_named(
    client: TestClient,
    x: Axis,
    y: Axis,
    reason: str,
) -> None:
    """The job route names the fault of the axes as the direct route does."""
    payload = {**DECAY, "equations": ["dv/dt = -g*v/tau + I"], **_grid(x, y)}
    direct = client.post("/api/heatmap", json=payload)
    refused = client.post("/api/analysis/jobs", json={"analysis": "heatmap", "payload": payload})
    assert (direct.status_code, refused.status_code) == (422, 422)
    assert direct.json()["detail"]["reason"] == reason
    assert refused.json()["detail"] == {"error": "invalid_analysis_payload", "reason": reason}


def test_a_simulation_beyond_the_synchronous_limit_is_admitted(client: TestClient) -> None:
    """The first step is judged by the limit of a job, and the job computes every step."""
    payload = {**DECAY, "duration": 10_000.1}
    direct = client.post("/api/simulate", json=payload)
    assert direct.json()["detail"]["execution_mode"] == "job_required"
    admitted = client.post("/api/analysis/jobs", json={"analysis": "simulate", "payload": payload})
    assert admitted.status_code == 200, admitted.text
    record = _poll_job_completed(client, admitted.json()["status_route"], timeout_s=60.0)
    assert record["result"]["experiment"]["steps"]["n_steps"] == 100_001


def test_a_heatmap_that_can_run_keeps_every_point(client: TestClient) -> None:
    """The first steps leave the measurement alone, also when the seed itself is an axis."""
    payload = {
        "model_name": "PoissonNeuron",
        "dt": 1.0,
        "duration": 16.0,
        **_grid(("rate_hz", 50.0, 250.0, 3), ("seed", 1.0, 4.0, 4)),
    }
    admitted = client.post("/api/analysis/jobs", json={"analysis": "heatmap", "payload": payload})
    assert admitted.status_code == 200, admitted.text
    record = _poll_job_completed(client, admitted.json()["status_route"], timeout_s=30.0)
    direct = client.post("/api/heatmap", json=payload).json()
    assert record["result"]["rates"] == direct["rates"]
    single = {"name": "PoissonNeuron", "dt": 1.0, "duration": 16.0}
    assert direct["rates"][1] == [
        client.post(
            "/api/models/simulate", json={**single, "params": {"rate_hz": rate, "seed": 2}}
        ).json()["stats"]["rate_hz"]
        for rate in (50.0, 150.0, 250.0)
    ]
    assert max(map(max, direct["rates"])) > 0.0


def test_a_sweep_of_the_time_step_is_judged_by_each_step(client: TestClient) -> None:
    """A step that fits into the duration is admitted; a longer and a tiny one are named."""
    payload: dict[str, Any] = {
        "model_name": "PoissonNeuron",
        "duration": 0.5,
        "dt": None,
        **_grid(("dt_ms", 0.125, 0.5, 4), ("rate_hz", 50.0, 250.0, 3)),
    }
    admitted = client.post("/api/analysis/jobs", json={"analysis": "heatmap", "payload": payload})
    assert admitted.status_code == 200, admitted.text
    record = _poll_job_completed(client, admitted.json()["status_route"], timeout_s=30.0)
    assert record["result"]["total_points"] == 12

    for changes, error, reason in (
        (
            {"duration": 0.25},
            "invalid_analysis_payload",
            "duration 0.25 ms with a step of 0.375 ms yields no complete step",
        ),
        (
            {"x_min": 0.5, "x_max": 2.0**-23},
            "experiment_rejected",
            "4194304 steps exceed the limit of 2000000 for one run of a job; the run is not "
            "shortened, reduce duration or increase dt",
        ),
    ):
        refused = client.post(
            "/api/analysis/jobs", json={"analysis": "heatmap", "payload": {**payload, **changes}}
        )
        assert refused.status_code == 422, refused.text
        detail = refused.json()["detail"]
        assert (detail["error"], detail["field"], detail["reason"]) == (error, "duration", reason)
        assert detail.get("recommended_route") is None


def _worker_record(root: Path, analysis: str, payload: dict[str, Any]) -> StudioJobRecord:
    """Give the payload to a real worker without the admission of the route."""
    manager = StudioJobManager(
        root=root, allowed_kinds=frozenset({"analysis"}), default_timeout_seconds=30.0
    )
    try:
        job = manager.submit_process_task(
            kind="analysis",
            owner="studio",
            request_id=None,
            task_path="sc_neurocore.studio.api.analysis_jobs:execute_analysis_process_task",
            payload={
                "analysis": analysis,
                "payload": payload,
                "parameter_order": list(payload.get("params") or {}),
            },
        )
        return manager.wait(job.job_id, timeout_seconds=30.0)
    finally:
        manager.close()


@pytest.mark.parametrize(
    ("analysis", "payload", "sentence", "diagnostic"),
    [
        (
            "bifurcation",
            {**MAP, **_sweep("k", 0.14, 1.0)},
            ANALYSIS_INPUT_REFUSED,
            f"constructor: {CONSTRUCTOR}",
        ),
        (
            "simulate",
            {**DECAY, "equations": ["dv/dt = -v/("]},
            ANALYSIS_INPUT_REFUSED,
            "Invalid equation syntax: '-v/('",
        ),
        (
            "simulate",
            {**DECAY, "equations": ["dv/dt = 10 / (1 - v)"]},
            ANALYSIS_RUN_FAILED,
            "ode (python) failed at step 1: the equation divides by zero",
        ),
        (
            "heatmap",
            {**DECAY, **_grid(("tau", 0.0, 1.0, 3), ("g", 1.0, 2.0, 3))},
            HEATMAP_INCOMPLETE_MESSAGE,
            HEATMAP_INCOMPLETE_MESSAGE,
        ),
    ],
    ids=["model", "equation", "later step", "heatmap"],
)
def test_a_worker_says_what_kind_of_fault_ended_the_analysis(
    tmp_path: Path, analysis: str, payload: dict[str, Any], sentence: str, diagnostic: str
) -> None:
    """The caller reads a sentence of the vocabulary; the diagnostic stays in custody."""
    record = _worker_record(tmp_path, analysis, payload)
    assert record.status == "failed"
    assert record.public_error == sentence
    assert record.to_public_dict()["error"] == sentence
    assert record.error == diagnostic
