# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio analysis job route tests

"""Route-level tests for asynchronous heavy-analysis job submission."""

from __future__ import annotations

import math
import sqlite3
import threading
import time
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from starlette.testclient import TestClient

from sc_neurocore.studio.api.analysis_jobs import AnalysisJobValidationError, submit_analysis_job
from sc_neurocore.studio.api.schemas import AnalysisJobRequest
from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform import StudioRuntimeSettings
from sc_neurocore.studio.platform.jobs import StudioJobContext, StudioJobManager
from sc_neurocore.studio.platform.jobs_admission import StudioJobQueueFull
from sc_neurocore.studio.platform.policy_routes import (
    build_default_studio_route_policy_registry,
)
from tools.host_limits import time_limit


def _poll_job_completed(
    client: TestClient, status_route: str, *, timeout_s: float | None = None
) -> dict[str, Any]:
    """Poll until completion, scaling only the default when the wait starts.

    Callers supplying a timeout pass the final wall-clock budget in seconds.
    """
    if timeout_s is None:
        timeout_s = time_limit(10.0)
    deadline = time.monotonic() + timeout_s
    last: dict[str, Any] = {}
    while time.monotonic() < deadline:
        response = client.get(status_route)
        assert response.status_code == 200
        last = dict(response.json())
        if last.get("status") == "completed":
            return last
        if last.get("status") in {"failed", "timed_out", "cancelled"}:
            pytest.fail(f"job terminal non-success: {last.get('status')}: {last.get('error')}")
        time.sleep(0.05)
    pytest.fail(f"job did not complete within {timeout_s}s; last={last}")


def test_analysis_and_model_scan_job_routes_are_registered_in_route_policy() -> None:
    """New job routes must be present in the default policy inventory."""
    registry = build_default_studio_route_policy_registry()
    scan_job = registry.policy_for("POST", "/api/models/scan/jobs")
    analysis_job = registry.policy_for("POST", "/api/analysis/jobs")
    assert scan_job.audit_action == "studio.models.scan.job"
    assert analysis_job.audit_action == "studio.analysis.job"


def test_a_manager_that_runs_no_analyses_refuses_one_by_its_public_code(tmp_path: Path) -> None:
    """Every refusal other than a full queue keeps the one stable code of the analysis route."""
    manager = StudioJobManager(
        root=tmp_path,
        allowed_kinds=frozenset({"compiler"}),
        default_timeout_seconds=time_limit(30.0),
    )
    request = AnalysisJobRequest(
        analysis="simulate",
        payload={"equations": ["dv/dt = -v"], "duration": 1.0, "dt": 0.125},
    )
    with pytest.raises(AnalysisJobValidationError) as refused:
        submit_analysis_job(manager, request)
    assert refused.value.to_public_detail() == {"error": "analysis_job_rejected"}
    assert manager.list_records() == ()


def test_full_analysis_queue_refuses_submission_and_can_accept_retry(tmp_path: Path) -> None:
    """Keep the running job, omit the refusal from custody and allow the next submission."""
    manager = StudioJobManager(
        root=tmp_path,
        allowed_kinds=frozenset({"analysis"}),
        default_timeout_seconds=time_limit(30.0),
        max_concurrent_jobs=1,
        max_queued_jobs=0,
    )
    release = threading.Event()

    def hold_slot(_: StudioJobContext) -> dict[str, object]:
        """Hold an admitted worker slot while another request arrives."""
        return {"released": release.wait(time_limit(20.0))}

    request = AnalysisJobRequest(
        analysis="simulate",
        payload={"equations": ["dv/dt = -v"], "duration": 1.0, "dt": 0.125},
    )
    try:
        running = manager.submit(kind="analysis", owner="studio", request_id=None, task=hold_slot)
        with pytest.raises(StudioJobQueueFull) as refused:
            submit_analysis_job(manager, request)
        assert (refused.value.running, refused.value.queued, refused.value.limit) == (1, 0, 0)
        assert [record.job_id for record in manager.list_records()] == [running.job_id]
        release.set()
        assert manager.wait(running.job_id, timeout_seconds=time_limit(20.0)).result == {
            "released": True
        }

        retry = submit_analysis_job(manager, request)
        completed = manager.wait(retry["job_id"], timeout_seconds=time_limit(20.0))
        assert completed.status == "completed", completed.error
        assert completed.result is not None and completed.result["n_steps"] == 8
    finally:
        release.set()
        manager.close()


@pytest.mark.parametrize(
    "order_field",
    [{}, {"parameter_order": ["unknown"]}],
    ids=["missing-transport-field", "misbound-parameter-order"],
)
def test_process_analysis_refuses_inconsistent_durable_envelope(
    tmp_path: Path, order_field: dict[str, object]
) -> None:
    """Fail the actual process job before publishing a result for inconsistent custody."""
    manager = StudioJobManager(
        root=tmp_path,
        allowed_kinds=frozenset({"analysis"}),
        default_timeout_seconds=time_limit(30.0),
    )
    payload = {
        "analysis": "simulate",
        "payload": {"equations": ["dv/dt = -v/tau"], "params": {"tau": 10.0}, "duration": 1.0},
        **order_field,
    }
    try:
        submitted = manager.submit_process_task(
            kind="analysis",
            owner="studio",
            request_id=None,
            task_path="sc_neurocore.studio.api.analysis_jobs:execute_analysis_process_task",
            payload=payload,
        )
        refused = manager.wait(submitted.job_id, timeout_seconds=time_limit(20.0))
        assert refused.status == "failed"
        assert refused.error == "invalid_analysis_payload"
        assert refused.result is None
        assert manager.record(submitted.job_id).to_public_dict() == refused.to_public_dict()
    finally:
        manager.close()


@pytest.mark.parametrize("trace", ["analysis-custody-trace", "invalid trace", None])
def test_analysis_job_polls_to_completed_with_analysis_result_schema(trace: str | None) -> None:
    """POST /api/analysis/jobs must reach completed with a real analysis payload."""
    with TestClient(
        create_app(StudioRuntimeSettings()),
        base_url="http://127.0.0.1",
        headers={"sec-fetch-site": "none"},
    ) as client:
        response = client.post(
            "/api/analysis/jobs",
            headers={} if trace is None else {"x-request-id": trace},
            json={
                "analysis": "bifurcation",
                "payload": {
                    "equations": ["dv/dt = (-v + I)/tau_m"],
                    "params": {"tau_m": 10.0},
                    "init": {"v": 0.0},
                    "sweep_param": "tau_m",
                    "sweep_min": 5.0,
                    "sweep_max": 15.0,
                    "sweep_steps": 5,
                    "duration": 50.0,
                    "dt": 0.1,
                    "current": 10.0,
                },
            },
        )
        assert response.status_code == 200
        payload = response.json()
        assert payload["execution_mode"] == "async_job"
        assert payload["schema_version"] == "studio.analysis.job.v1"
        assert payload["analysis"] == "bifurcation"
        completed = _poll_job_completed(client, payload["status_route"])
        assert completed["status"] == "completed"
        assert completed["kind"] == "analysis"
        normalised_trace = response.headers["x-request-id"]
        assert normalised_trace
        assert completed["request_id"] == normalised_trace
        if trace == "analysis-custody-trace":
            assert normalised_trace == trace
        else:
            assert normalised_trace != trace
        assert completed["owner"] == "studio"
        result = completed["result"]
        assert isinstance(result, dict)
        assert completed["execution_model"] == "process"
        assert result["param_name"] == "tau_m"
        assert len(result["param_values"]) == len(result["attractors"]) == 5
        assert result["analysis_metadata"]["schema_version"] == "studio.analysis-result.v1"


@pytest.mark.parametrize(
    ("analysis", "config"),
    [
        ("fi_curve", {"equations": ["dv/dt = I"]}),
        ("frequency_response", {"model_name": "GatedLIFNeuron"}),
        (
            "bifurcation",
            {
                "model_name": "GatedLIFNeuron",
                "sweep_param": "gate_v",
                "sweep_min": 0.1,
                "sweep_max": 0.5,
            },
        ),
        (
            "heatmap",
            {
                "model_name": "GatedLIFNeuron",
                "param_x": "gate_v",
                "x_min": 0.1,
                "x_max": 0.5,
                "param_y": "gate_i",
                "y_min": 0.5,
                "y_max": 1.0,
            },
        ),
        ("sensitivity", {"model_name": "GatedLIFNeuron", "params": {"gate_v": 0.5}}),
    ],
)
def test_unrepresentable_analysis_clock_never_allocates_a_job(
    tmp_path: Path, analysis: str, config: dict[str, Any]
) -> None:
    """Refuse invalid timing before durable admission of any parameter sweep."""
    root = tmp_path / "jobs"
    with TestClient(
        create_app(
            StudioRuntimeSettings(
                job_root_path=str(root), job_default_timeout_seconds=time_limit(900)
            )
        ),
        base_url="http://127.0.0.1",
        headers={"sec-fetch-site": "none"},
    ) as client:
        response = client.post(
            "/api/analysis/jobs",
            json={"analysis": analysis, "payload": {**config, "duration": 1e200, "dt": 1e-200}},
        )
        assert response.status_code == 422, response.text
        detail = response.json()["detail"]
        assert detail["limit"] == "timestep"
        assert "increase the timestep" in detail["reason"]
        with closing(
            sqlite3.connect(f"file:{root / 'job_ledger.sqlite3'}?mode=ro", uri=True)
        ) as ledger:
            assert ledger.execute("SELECT COUNT(*) FROM jobs").fetchone() == (0,)
        assert not any(child.is_dir() for child in root.iterdir())


def test_macro_step_job_refuses_adjacent_clock_and_runs_exact_profile(tmp_path: Path) -> None:
    """Refuse the near profile before persistence, then complete an actual job."""
    root = tmp_path / "jobs"
    with TestClient(
        create_app(
            StudioRuntimeSettings(
                job_root_path=str(root), job_default_timeout_seconds=time_limit(900)
            )
        ),
        base_url="http://127.0.0.1",
        headers={"sec-fetch-site": "none"},
    ) as client:
        body = {"model_name": "WangBuzsakiNeuron", "duration": 2.0}
        different_clock = {
            "analysis": "simulate",
            "payload": {**body, "dt": math.nextafter(0.01, 0.0)},
        }
        invalid = client.post("/api/analysis/jobs", json=different_clock)
        assert invalid.status_code == 422, invalid.text
        direct = client.post("/api/models/simulate", json=different_clock["payload"])
        assert direct.status_code == 422, direct.text
        assert invalid.json()["detail"] == {
            **direct.json()["detail"],
            "error": "invalid_analysis_payload",
        }
        with closing(
            sqlite3.connect(f"file:{root / 'job_ledger.sqlite3'}?mode=ro", uri=True)
        ) as ledger:
            assert ledger.execute("SELECT COUNT(*) FROM jobs").fetchone() == (0,)

        admitted = client.post(
            "/api/analysis/jobs", json={"analysis": "simulate", "payload": {**body, "dt": 0.01}}
        )
        assert admitted.status_code == 200, admitted.text
        complete = _poll_job_completed(
            client, admitted.json()["status_route"], timeout_s=time_limit(30.0)
        )
        assert complete["execution_model"] == "process"
        result = complete["result"]
        assert result["time"] == [0.5, 1.0, 1.5, 2.0]
        assert result["effective_inputs"]["dt"] == 0.01


LONG_RUN = {
    "equations": ["dv/dt = a * I"],
    "threshold": "v > 1",
    "reset": "v = 0",
    "params": {"a": 0.01},
    "current": 1.0,
    "duration": 10_000.1,
    "dt": 0.1,
}
SWEEPS: dict[str, dict[str, Any]] = {
    "fi_curve": {"i_min": 1.0, "i_max": 2.0, "i_steps": 2},
    "frequency_response": {
        "bias": 1.0,
        "depth": 0.5,
        "freq_min": 10.0,
        "freq_max": 10.0,
        "n_freqs": 3,
    },
    "bifurcation": {
        "sweep_param": "a",
        "sweep_min": 0.01,
        "sweep_max": 0.02,
        "sweep_steps": 5,
    },
    "heatmap": {
        "param_x": "a",
        "x_min": 0.01,
        "x_max": 0.02,
        "x_steps": 3,
        "param_y": "b",
        "y_min": 0.0,
        "y_max": 1.0,
        "y_steps": 3,
    },
    "sensitivity": {},
}
RUNS = {
    "fi_curve": 2,
    "frequency_response": 3,
    "bifurcation": 5,
    "heatmap": 9,
    "sensitivity": 3,
}
SWEEP_ROUTES = {
    "fi_curve": "/api/fi-curve",
    "frequency_response": "/api/freq-response",
    "bifurcation": "/api/bifurcation",
    "heatmap": "/api/heatmap",
    "sensitivity": "/api/sensitivity",
}


@pytest.mark.parametrize("analysis", SWEEPS)
def test_a_job_runs_the_sweep_that_the_direct_route_sends_to_it(
    tmp_path: Path, analysis: str
) -> None:
    """A run one step above the synchronous limit is refused directly and measured by a job."""
    payload = {**LONG_RUN, **SWEEPS[analysis]}
    if analysis == "heatmap":
        payload["equations"] = ["dv/dt = a * I + 0 * b"]
    with TestClient(
        create_app(
            StudioRuntimeSettings(
                job_root_path=str(tmp_path / "jobs"), job_default_timeout_seconds=time_limit(900)
            )
        ),
        base_url="http://127.0.0.1",
        headers={"sec-fetch-site": "none"},
    ) as client:
        direct = client.post(SWEEP_ROUTES[analysis], json=payload)
        assert direct.status_code == 422, direct.text
        assert direct.json()["detail"] == {
            "error": "experiment_rejected",
            "field": "duration",
            "reason": (
                "100001 steps exceed the synchronous limit of 100000; the run is not shortened, "
                "submit it as a job, reduce duration or increase dt"
            ),
            "execution_mode": "job_required",
            "recommended_route": "POST /api/analysis/jobs",
        }
        admitted = client.post(
            "/api/analysis/jobs", json={"analysis": analysis, "payload": payload}
        )
        assert admitted.status_code == 200, admitted.text
        assert admitted.json()["projected_simulations"] == RUNS[analysis]
        record = _poll_job_completed(
            client, admitted.json()["status_route"], timeout_s=time_limit(120.0)
        )
    result = record["result"]
    slow, fast = (_rate(payload, drive) for drive in (0.01, 0.02))
    if analysis == "fi_curve":
        assert result["rates"] == [slow, fast]
    elif analysis == "frequency_response":
        assert result["cycles"] == [100] * 3
        assert result["rates"] == [_modulated_rate(payload)] * 3
    elif analysis == "bifurcation":
        assert [round(min(extrema)) for extrema in result["attractors"]] == [0] * 5
    elif analysis == "heatmap":
        assert [[row[0], row[-1]] for row in result["rates"]] == [[slow, fast]] * 3
    else:
        assert result["base_rate"] == slow


@pytest.mark.parametrize("analysis", ["fi_curve", "frequency_response", "sensitivity"])
def test_a_job_runs_the_long_sweep_of_a_catalogue_model(tmp_path: Path, analysis: str) -> None:
    """A model with its own clock is measured over every step, as the equations are."""
    payload = {
        "model_name": "GatedLIFNeuron",
        "params": {"gate_v": 0.5},
        "current": 1.0,
        "duration": 100_001.0,
        "dt": 1.0,
        **SWEEPS[analysis],
    }
    with TestClient(
        create_app(
            StudioRuntimeSettings(
                job_root_path=str(tmp_path / "jobs"), job_default_timeout_seconds=time_limit(900)
            )
        ),
        base_url="http://127.0.0.1",
        headers={"sec-fetch-site": "none"},
    ) as client:
        direct = client.post(SWEEP_ROUTES[analysis], json=payload)
        assert direct.status_code == 422, direct.text
        assert direct.json()["detail"]["execution_mode"] == "job_required"
        admitted = client.post(
            "/api/analysis/jobs", json={"analysis": analysis, "payload": payload}
        )
        assert admitted.status_code == 200, admitted.text
        record = _poll_job_completed(
            client, admitted.json()["status_route"], timeout_s=time_limit(120.0)
        )
    assert record["result"]["analysis_metadata"]["analysis_type"] == analysis


def _rate(payload: dict[str, Any], drive: float) -> float:
    """Return the published rate of an integrator from the steps up to its threshold."""
    level = 0.0
    needed = 0
    while level <= 1.0:
        level += drive * payload["dt"]
        needed += 1
    steps = round(payload["duration"] / payload["dt"])
    return float(1000 * (steps // needed) / (steps * payload["dt"]))


def _modulated_rate(payload: dict[str, Any]) -> float:
    """Return the rate of an integrator under a sine drive over its whole cycles."""
    step = payload["dt"]
    cycles = int(payload["duration"] * payload["freq_min"] / 1000.0)
    window = cycles * 1000.0 / payload["freq_min"]
    level = 0.0
    spikes = 0
    for index in range(round(window / step)):
        phase = 2.0 * math.pi * payload["freq_min"] * index * step / 1000.0
        drive = payload["bias"] * (1.0 + payload["depth"] * math.sin(phase))
        level += payload["params"]["a"] * drive * step
        if level > 1.0:
            spikes += 1
            level = 0.0
    return float(1000.0 * spikes / window)


@pytest.mark.parametrize("first", [0.625, 0.125], ids=["last point", "first point"])
def test_a_sweep_of_the_time_step_is_not_shortened(tmp_path: Path, first: float) -> None:
    """One point needs one step more than the direct route runs; the job runs all of it."""
    payload: dict[str, Any] = {
        "model_name": "PoissonNeuron",
        "duration": 12_500.125,
        "dt": None,
        "param_x": "dt_ms",
        "x_min": first,
        "x_max": 0.75 - first,
        "x_steps": 3,
        "param_y": "rate_hz",
        "y_min": 50.0,
        "y_max": 100.0,
        "y_steps": 3,
    }
    with TestClient(
        create_app(
            StudioRuntimeSettings(
                job_root_path=str(tmp_path / "jobs"), job_default_timeout_seconds=time_limit(900)
            )
        ),
        base_url="http://127.0.0.1",
        headers={"sec-fetch-site": "none"},
    ) as client:
        shorter = client.post("/api/heatmap", json={**payload, "duration": 12_500.0})
        assert shorter.status_code == 200, shorter.text
        direct = client.post("/api/heatmap", json=payload)
        assert direct.status_code == 422, direct.text
        detail = direct.json()["detail"]
        assert detail["reason"].startswith("100001 steps exceed the synchronous limit of 100000;")
        assert detail["execution_mode"] == "job_required"
        admitted = client.post(
            "/api/analysis/jobs", json={"analysis": "heatmap", "payload": payload}
        )
        assert admitted.status_code == 200, admitted.text
        record = _poll_job_completed(
            client, admitted.json()["status_route"], timeout_s=time_limit(120.0)
        )
    assert record["result"]["x_values"] == [first, 0.375, 0.75 - first]


@pytest.mark.parametrize("analysis", ["simulate", *SWEEPS])
def test_a_run_above_the_limit_of_a_job_is_refused_before_admission(
    tmp_path: Path, analysis: str
) -> None:
    """The refusal names no other route, because none runs it, and no job is stored."""
    payload = {**LONG_RUN, **SWEEPS.get(analysis, {}), "duration": 200_000.1}
    root = tmp_path / "jobs"
    with TestClient(
        create_app(
            StudioRuntimeSettings(
                job_root_path=str(root), job_default_timeout_seconds=time_limit(900)
            )
        ),
        base_url="http://127.0.0.1",
        headers={"sec-fetch-site": "none"},
    ) as client:
        refused = client.post("/api/analysis/jobs", json={"analysis": analysis, "payload": payload})
        assert refused.status_code == 422, refused.text
        assert refused.json()["detail"] == {
            "error": "experiment_rejected",
            "field": "duration",
            "reason": (
                "2000001 steps exceed the limit of 2000000 for one run of a job; "
                "the run is not shortened, reduce duration or increase dt"
            ),
            "execution_mode": "refused",
            "recommended_route": None,
        }
        assert client.get("/api/studio/jobs").json()["jobs"] == []


def test_over_budget_heatmap_recommends_existing_analysis_jobs_route() -> None:
    """Heavy analysis budget rejections must advertise a live job route."""
    with TestClient(
        create_app(StudioRuntimeSettings(max_sync_analysis_total_steps=10)),
        base_url="http://127.0.0.1",
        headers={"sec-fetch-site": "none"},
    ) as client:
        response = client.post(
            "/api/heatmap",
            json={
                "model_name": "LIFNeuron",
                "param_x": "tau_m",
                "x_min": 1.0,
                "x_max": 10.0,
                "x_steps": 10,
                "param_y": "R",
                "y_min": 1.0,
                "y_max": 10.0,
                "y_steps": 10,
                "duration": 100.0,
                "dt": 0.1,
            },
        )
        assert response.status_code == 422
        detail = response.json()["detail"]
        assert detail["execution_mode"] == "job_required"
        assert detail["recommended_route"] == "POST /api/analysis/jobs"
        assert detail["async_required"] is True


def test_process_job_executes_every_complete_decimal_step(tmp_path: Path) -> None:
    """Preserve admission, sampled drive and observation when a job crosses a process boundary."""
    with TestClient(
        create_app(
            StudioRuntimeSettings(
                job_root_path=str(tmp_path / "jobs"), job_default_timeout_seconds=time_limit(900)
            )
        ),
        base_url="http://127.0.0.1",
        headers={"sec-fetch-site": "none"},
    ) as client:
        response = client.post(
            "/api/analysis/jobs",
            json={
                "analysis": "simulate",
                "payload": {
                    "name": "AdaptiveThresholdIFNeuron",
                    "duration": 0.3,
                    "dt": 0.1,
                    "current": 20.0,
                },
            },
        )
        assert response.status_code == 200, response.text
        record = _poll_job_completed(
            client, response.json()["status_route"], timeout_s=time_limit(30.0)
        )
        assert record["execution_model"] == "process"
        result = record["result"]
        assert result["n_steps"] == result["experiment"]["steps"]["n_steps"] == 3
        assert result["raw"]["drive"] == [20.0, 20.0, 20.0]
        assert result["time"] == pytest.approx([0.1, 0.2, 0.3])


def test_fresh_fi_curve_process_result_replays_with_its_recorded_seed() -> None:
    """A queued curve reports one usable seed for all its stochastic samples."""
    with TestClient(
        create_app(StudioRuntimeSettings()),
        base_url="http://127.0.0.1",
        headers={"sec-fetch-site": "none"},
    ) as client:
        payload = {
            "model_name": "PoissonNeuron",
            "dt": 1,
            "duration": 128,
            "i_min": 25,
            "i_max": 225,
            "i_steps": 3,
        }
        response = client.post(
            "/api/analysis/jobs",
            json={"analysis": "fi_curve", "payload": {**payload, "trial": "fresh"}},
        )
        assert response.status_code == 200, response.text
        record = _poll_job_completed(client, response.json()["status_route"])
        assert record["execution_model"] == "process"
        curve = record["result"]
        assert curve["randomness"]["seed_source"] == "drawn"
        assert curve["randomness"]["effective_trial"] == "fresh"
        seed = curve["randomness"]["seed"]
        assert 1 <= seed <= 65535

        replay = {**payload, "trial": "replay", "seed": seed}
        direct_response = client.post("/api/fi-curve", json=replay)
        assert direct_response.status_code == 200, direct_response.text
        direct = direct_response.json()
        assert direct["currents"] == curve["currents"] == [25.0, 125.0, 225.0]
        assert direct["rates"] == curve["rates"]
        assert direct["randomness"]["seed"] == seed
        assert (
            direct["analysis_metadata"]["result_sha256"]
            != curve["analysis_metadata"]["result_sha256"]
        )

        submitted = client.post(
            "/api/analysis/jobs", json={"analysis": "fi_curve", "payload": replay}
        )
        assert submitted.status_code == 200, submitted.text
        repeated = _poll_job_completed(client, submitted.json()["status_route"])
        assert repeated["result"]["rates"] == direct["rates"]
        assert repeated["result"]["randomness"] == direct["randomness"]
        assert repeated["result"]["analysis_metadata"] == direct["analysis_metadata"]
        assert (
            repeated["result"]["evidence_receipt"]["scope"] == direct["evidence_receipt"]["scope"]
        )
