# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Studio model-scan analysis budget route tests

"""Route-level tests for Studio model-scan budget enforcement."""

from __future__ import annotations

import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from sc_neurocore.studio.api.catalogue import build_catalogue_router
from sc_neurocore.studio.api.runtime import build_studio_api_context
from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.models import list_models
from sc_neurocore.studio.platform import StudioRuntimeSettings
from sc_neurocore.studio.platform.jobs_manager import StudioJobManager
from tools.host_limits import time_limit

_EXPIRY_SECONDS = 0.5  # expires: the scan must time out before completing the catalogue.


@pytest.fixture
def model_scan_client(tmp_path: Path, request: pytest.FixtureRequest) -> Iterator[TestClient]:
    """Own real scans with production limits and explicit stop-case overrides."""
    timeout = StudioRuntimeSettings().job_default_timeout_seconds
    if hasattr(request, "param"):
        reference = float(request.param)
        timeout = reference if reference == _EXPIRY_SECONDS else time_limit(reference)
    app = create_app(
        StudioRuntimeSettings(
            max_sync_analysis_simulations=2,
            job_default_timeout_seconds=timeout,
            job_root_path=str(tmp_path),
        )
    )
    with TestClient(app, base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}) as client:
        try:
            yield client
        finally:
            manager = app.state.studio_job_manager
            for record in manager.list_records():
                if record.status not in {"completed", "failed", "timed_out", "cancelled"}:
                    manager.cancel(record.job_id)
                    manager.wait(record.job_id, time_limit(15.0))
            manager._ledger.close()


@pytest.mark.parametrize(
    ("model_scan_client", "stop"),
    [(30.0, "cancel"), (_EXPIRY_SECONDS, "timeout")],
    indirect=["model_scan_client"],
)
def test_http_scan_reports_stopped_job_and_reusable_capacity(
    model_scan_client: TestClient, tmp_path: Path, stop: str
) -> None:
    """HTTP-submitted scans reflect real peer cancellation or execution timeout.

    Cancellation uses the existing public manager because no HTTP cancellation
    endpoint exists. This verifies backend lifecycle, not a browser Stop action.
    """
    client = model_scan_client
    response = client.post("/api/models/scan/jobs", headers={"x-request-id": "scan-custody-trace"})
    assert response.status_code == 200
    receipt = response.json()
    assert receipt["job"]["request_id"] == "scan-custody-trace"
    assert receipt["job"]["owner"] == "studio"
    observer = StudioJobManager(
        root=tmp_path,
        allowed_kinds=frozenset({"model_scan"}),
        default_timeout_seconds=time_limit(30.0),
    )
    try:
        if stop == "cancel":
            observer.cancel(receipt["job_id"])
        terminal = observer.wait(receipt["job_id"], time_limit(15.0))
        assert terminal.status == ("cancelled" if stop == "cancel" else "timed_out")
        visible = client.get(receipt["status_route"])
        assert visible.status_code == 200
        assert visible.json()["status"] == terminal.status
        assert visible.json()["execution_model"] == "process"
        assert visible.json()["result"] is None
        assert visible.json()["artifacts"] == []
        deadline = time.monotonic() + time_limit(5.0)
        while observer.status().admission["running"] and time.monotonic() < deadline:
            time.sleep(0.01)
        assert observer.status().admission["running"] == 0
        assert observer.status().admission["queued"] == 0
        health = client.get("/api/studio/jobs/status")
        assert health.status_code == 200
        assert health.json()["unreaped_workers"] == []
        history = observer.transitions(receipt["job_id"])
        assert observer.cancel(receipt["job_id"]) == terminal
        observer.reconcile()
        assert observer.transitions(receipt["job_id"]) == history
        next_job = observer.submit_process_task(
            kind="model_scan",
            owner="studio",
            request_id=None,
            task_path="sc_neurocore.studio.api.model_scan_jobs:execute_model_scan_process_task",
            payload={"current": 10.0, "duration": 1.0},
        )
        assert observer.wait(next_job.job_id, time_limit(30.0)).status == "completed"
        assert client.get(receipt["status_route"]).json() == visible.json()
    finally:
        for record in observer.list_records():
            if record.status not in {"completed", "failed", "timed_out", "cancelled"}:
                observer.cancel(record.job_id)
                observer.wait(record.job_id, time_limit(15.0))
        observer._ledger.close()


def test_model_scan_refuses_the_real_catalogue_above_the_fanout_limit(
    model_scan_client: TestClient,
) -> None:
    """Use the actual catalogue to verify the refusal and asynchronous route."""
    catalogue = model_scan_client.get("/api/models")
    assert catalogue.status_code == 200
    response = model_scan_client.get("/api/models/scan")
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["limit"] == "simulations"
    assert detail["projected"] == len(catalogue.json())
    assert detail["allowed"] == 2
    assert detail["execution_mode"] == "job_required"
    assert detail["async_required"] is True
    assert detail["recommended_route"] == "POST /api/models/scan/jobs"
    assert detail["schema_version"] == "studio.model-scan.v1"
    assert detail["evidence_classification"] == "analysis"
    assert "/home/" not in detail["reason"]
    assert "/media/" not in detail["reason"]


def test_http_and_stream_scan_admit_only_the_weighted_catalogue(
    tmp_path: Path,
) -> None:
    """Charge the runtime catalogue for its clocks, substeps and state widths."""
    origin = "http://127.0.0.1:8001"
    with TestClient(
        create_app(
            StudioRuntimeSettings(
                max_sync_analysis_steps_per_simulation=100_000,
                job_root_path=str(tmp_path / "per-model"),
            )
        ),
        base_url=origin,
        headers={"origin": origin},
    ) as client:
        refusal = client.get("/api/models/scan")
        assert refusal.status_code == 422, refusal.status_code
        detail = refusal.json()["detail"]
        assert detail["limit"] == "steps_per_simulation"
        # Wendling advances 11 state variables across 100,000 samples.
        assert detail["projected"] >= 1_100_000
        assert detail["allowed"] == 100_000
        max_member = detail["projected"]
        with client.websocket_connect("ws://127.0.0.1:8001/ws/progress") as socket:
            socket.send_json({"op": "scan"})
            while (frame := socket.receive_json())["type"] == "heartbeat":
                pass
            assert frame == {
                "type": "error",
                "code": "analysis_budget_exceeded",
                "msg": "Request exceeds synchronous analysis budget",
                "recommended_route": "POST /api/models/scan/jobs",
            }
            with pytest.raises(WebSocketDisconnect) as terminal:
                socket.receive_json()
            assert terminal.value.code == 1008

    with TestClient(
        create_app(
            StudioRuntimeSettings(
                max_sync_analysis_steps_per_simulation=max_member,
                max_sync_analysis_total_steps=max_member,
                job_root_path=str(tmp_path / "total"),
            )
        ),
        base_url=origin,
    ) as client:
        refusal = client.get("/api/models/scan")
        assert refusal.status_code == 422, refusal.status_code
        detail = refusal.json()["detail"]
        assert detail["limit"] == "total_steps"
        assert detail["allowed"] == max_member
        # Add the capped Jansen-Rit and Wong-Wang runs and the 100 macro
        # Hodgkin-Huxley calls, each with 100 substeps across four states.
        assert detail["projected"] >= 1_100_000 + 600_000 + 400_000 + 40_000
        total = detail["projected"]

    with TestClient(
        create_app(
            StudioRuntimeSettings(
                max_sync_analysis_steps_per_simulation=max_member,
                max_sync_analysis_total_steps=total,
                job_root_path=str(tmp_path / "exact"),
            )
        ),
        base_url=origin,
    ) as client:
        response = client.get("/api/models/scan")
        assert response.status_code == 200, response.text
        payload = response.json()
        assert payload["schema_version"] == "studio.model-scan.v1"
        assert payload["scan_metadata"]["evidence_classification"] == "analysis"
        assert [row["name"] for row in payload["models"]] == [
            row["name"] for row in client.get("/api/models").json()
        ]


def test_a_manager_that_takes_no_scans_refuses_the_job_with_its_reason(tmp_path: Path) -> None:
    """The caller of the job route learns why the manager refused, and no job is recorded."""
    application = FastAPI()
    context = build_studio_api_context(
        application, StudioRuntimeSettings(job_root_path=str(tmp_path / "jobs"))
    )
    context.studio_job_manager = StudioJobManager(
        root=tmp_path / "compiler",
        allowed_kinds=frozenset({"compiler"}),
        default_timeout_seconds=time_limit(30.0),
    )
    application.include_router(build_catalogue_router(context))

    response = TestClient(application).post("/api/models/scan/jobs")

    assert (response.status_code, response.json()) == (
        422,
        {"detail": "Studio job kind 'model_scan' is not allowed."},
    )
    assert context.studio_job_manager.list_records() == ()


def test_model_scan_job_route_polls_to_completed_with_model_scan_schema(
    model_scan_client: TestClient,
) -> None:
    """Complete the default catalogue scan within its reported production limit."""
    import time

    client = model_scan_client

    response = client.post("/api/models/scan/jobs")

    assert response.status_code == 200
    payload = response.json()
    assert payload["execution_mode"] == "async_job"
    assert payload["schema_version"] == "studio.model-scan.job.v1"
    assert isinstance(payload["job_id"], str)
    assert payload["job_id"].startswith("sj_")
    status_route = payload["status_route"]
    assert status_route == f"/api/studio/jobs/{payload['job_id']}"

    health = client.get("/api/studio/jobs/status")
    assert health.status_code == 200
    scan_profile = next(
        profile for profile in health.json()["resource_profiles"] if profile["kind"] == "model_scan"
    )
    assert (
        scan_profile["default_timeout_seconds"]
        == StudioRuntimeSettings().job_default_timeout_seconds
    )
    # Observe the reported production deadline; the full default scan is retained.
    deadline = time.monotonic() + float(scan_profile["default_timeout_seconds"]) + 1.0
    last: dict[str, Any] = {}
    while time.monotonic() < deadline:
        job_response = client.get(status_route)
        assert job_response.status_code == 200
        last = job_response.json()
        if last.get("status") == "completed":
            break
        if last.get("status") in {"failed", "timed_out", "cancelled"}:
            pytest.fail(f"model_scan job failed: {last.get('status')}: {last.get('error')}")
        time.sleep(0.05)
    else:
        pytest.fail(f"model_scan job did not complete: {last}")

    assert last["status"] == "completed"
    assert last["kind"] == "model_scan"
    assert last["execution_model"] == "process"
    result = last["result"]
    assert isinstance(result, dict)
    assert result["schema_version"] == "studio.model-scan.v1"
    assert result["scan_metadata"]["evidence_classification"] == "analysis"
    assert result["scan_metadata"]["schema_version"] == "studio.model-scan.v1"
    expected = {entry["name"] for entry in list_models()}
    assert {entry["name"] for entry in result["models"]} == expected
    metadata = result["scan_metadata"]
    assert metadata["model_count"] == len(expected)
    assert metadata["error_count"] == sum(entry["pattern"] == "error" for entry in result["models"])
    assert metadata["current"] == 10.0
    assert metadata["duration"] == 100.0
