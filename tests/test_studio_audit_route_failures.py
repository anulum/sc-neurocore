# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio audit route failure tests

"""Exercise audit and evidence failures through public Studio routes."""

from __future__ import annotations

import json
from pathlib import Path
from threading import Event, getprofile, setprofile
from types import FrameType
from typing import Any, Literal, cast

import pytest
from fastapi import FastAPI
from starlette.testclient import TestClient

from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform import (
    StudioJobManager,
    StudioRuntimeSettings,
)
from sc_neurocore.studio.platform.settings import DEFAULT_STUDIO_JOB_END_SECONDS
from tools.host_limits import time_limit


@pytest.fixture(scope="module")
def configured_app(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[FastAPI, TestClient, dict[str, Any], dict[str, Any]]:
    """Return a configured client with one valid quarantine archive."""
    root = tmp_path_factory.mktemp("studio-audit-routes")
    application = create_app(
        StudioRuntimeSettings(
            audit_log_path=str(root / "audit" / "studio.jsonl"),
            job_root_path=str(root / "jobs"),
        )
    )
    client = TestClient(
        application, base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}
    )
    response = client.post(
        "/api/studio/audit/quarantine/archive",
        json={"limit": 1},
    )
    assert response.status_code == 200
    manager = cast(StudioJobManager, application.state.studio_job_manager)
    job_id = response.json()["job_id"]
    archive = json.loads(
        manager.read_artifact(
            job_id,
            "evidence/audit-quarantine/archive.json",
        ).payload
    )
    manifest = json.loads(
        manager.read_artifact(
            job_id,
            "evidence/audit-quarantine/manifest.json",
        ).payload
    )
    assert isinstance(archive, dict)
    assert isinstance(manifest, dict)
    return application, client, archive, manifest


@pytest.mark.parametrize(
    ("method", "route", "payload"),
    [
        ("get", "/api/studio/audit/export", None),
        ("get", "/api/studio/audit/quarantine/export", None),
        ("post", "/api/studio/audit/quarantine/archive", {"limit": 1}),
        ("post", "/api/studio/evidence/bundle", {"include_audit": True}),
    ],
)
def test_audit_exports_require_jsonl_sink(
    method: str,
    route: str,
    payload: dict[str, Any] | None,
) -> None:
    """Require persistent JSONL custody before offering an audit export."""
    client = TestClient(
        create_app(), base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}
    )

    response = client.get(route) if method == "get" else client.post(route, json=payload)

    assert response.status_code == 409
    assert response.json()["detail"] == "audit_export_unavailable"


@pytest.mark.parametrize(
    "route",
    [
        "/api/studio/audit/export",
        "/api/studio/audit/quarantine/export",
    ],
)
@pytest.mark.parametrize("limit", [0, 1001])
def test_audit_exports_reject_out_of_range_limit(
    configured_app: tuple[FastAPI, TestClient, dict[str, Any], dict[str, Any]],
    route: str,
    limit: int,
) -> None:
    """Refuse audit-export page sizes outside the declared request bounds."""
    _, client, _, _ = configured_app

    response = client.get(route, params={"limit": limit})

    assert response.status_code == 422


@pytest.mark.parametrize(
    ("method", "route", "payload", "detail"),
    [
        (
            "get",
            "/api/studio/audit/export",
            None,
            "audit_export_failed",
        ),
        (
            "post",
            "/api/studio/evidence/bundle",
            {"include_audit": True},
            "audit_export_failed",
        ),
        (
            "get",
            "/api/studio/audit/quarantine/export",
            None,
            "audit_quarantine_export_failed",
        ),
        (
            "post",
            "/api/studio/audit/quarantine/archive",
            {"limit": 1},
            "audit_quarantine_export_failed",
        ),
    ],
)
def test_audit_sink_failures_are_path_free(
    tmp_path: Path,
    method: str,
    route: str,
    payload: dict[str, Any] | None,
    detail: str,
) -> None:
    """Refuse export when a configured audit file is a directory.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated audit and jobs storage.
    method : str
        Request method for the export route.
    route : str
        Public Studio route for the export.
    payload : dict or None
        JSON request body for routes that accept one.
    detail : str
        Path-free public error for the operation.
    """
    audit_path = tmp_path / "studio-audit.jsonl"
    audit_path.mkdir()
    settings = StudioRuntimeSettings(
        audit_log_path=str(audit_path), job_root_path=str(tmp_path / "jobs")
    )
    with TestClient(
        create_app(settings), base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}
    ) as client:
        health = client.get("/api/studio/audit/status")
        assert health.status_code == 200
        assert health.json()["healthy"] is False
        before = client.get("/api/studio/jobs").json()

        response = client.request(method, route, json=payload)

        assert response.status_code == 503
        assert response.json() == {"detail": detail}
        assert str(audit_path) not in response.text
        assert client.get("/api/studio/jobs").json() == before


@pytest.mark.parametrize(
    ("route", "owner"),
    [
        ("/api/studio/audit/quarantine/archive", "studio-audit-quarantine"),
        ("/api/studio/audit/quarantine/archive/restore", "studio-audit-quarantine-restore"),
        ("/api/studio/evidence/bundle", "studio-evidence"),
    ],
)
@pytest.mark.parametrize("failure", ["artifact_limit", "deadline", "wait"])
def test_audit_export_worker_records_real_failure(
    tmp_path: Path,
    configured_app: tuple[FastAPI, TestClient, dict[str, Any], dict[str, Any]],
    route: str,
    owner: str,
    failure: str,
) -> None:
    """Report the actual failed or expired process job and publish no artifacts.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated audit and worker storage for each operator limit.
    configured_app : tuple
        Existing app fixture with a worker-generated archive and manifest.
    route : str
        Public export or restore entry point.
    owner : str
        Job owner the route should use for this operation.
    failure : str
        Operator constraint or delayed supervisor startup.
    """
    _, _, archive, manifest = configured_app
    payload: dict[str, object]
    if route.endswith("/restore"):
        payload = {"archive": archive, "manifest": manifest}
    elif route.endswith("/archive"):
        payload = {"limit": 1}
    else:
        payload = {"include_audit": False}
    deadline = failure == "deadline"
    delayed = failure == "wait"
    job_seconds = time_limit(120)
    if delayed:
        job_seconds = 2.0  # expires: the supervisor is held
    elif deadline:
        job_seconds = 0.01  # expires: no worker is so fast
    settings = StudioRuntimeSettings(
        audit_log_path=str(tmp_path / "audit.jsonl"),
        job_root_path=str(tmp_path / "jobs"),
        job_default_timeout_seconds=job_seconds,
        job_end_seconds=1.0 if delayed else DEFAULT_STUDIO_JOB_END_SECONDS,
        job_max_artifact_bytes=1 if failure == "artifact_limit" else 1024 * 1024,
    )
    app = create_app(settings)
    manager = cast(StudioJobManager, app.state.studio_job_manager)
    supervisor = StudioJobManager._run_process_supervised.__code__
    reached, resume = Event(), Event()
    previous_profile = getprofile()

    def wait_before_worker(
        frame: FrameType,
        event: Literal["call", "return", "c_call", "c_return", "c_exception"],
        arg: object,
    ) -> None:
        if event == "call" and frame.f_code is supervisor and frame.f_locals.get("self") is manager:
            reached.set()
            resume.wait(time_limit(300))
        if previous_profile is not None:
            previous_profile(frame, event, arg)

    with TestClient(app, base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}) as client:
        if delayed:
            setprofile(wait_before_worker)
        try:
            response = client.post(route, json=payload)

            if delayed:
                expected_status, detail, job_status = 503, "studio_job_wait_exceeded", "pending"
                assert reached.is_set(), "The real supervisor did not reach the start barrier."
            elif deadline:
                expected_status, detail, job_status = 504, "studio_job_timed_out", "timed_out"
            else:
                expected_status, detail, job_status = 500, "studio_job_failed", "failed"
            assert response.status_code == expected_status, response.text
            jobs = client.get("/api/studio/jobs")
            assert jobs.status_code == 200
            (record,) = jobs.json()["jobs"]
            failed = {"error": detail, "message": record["error"], "job_id": record["job_id"]}
            assert response.json() == {"detail": failed if expected_status == 500 else detail}
            assert record["owner"] == owner
            assert record["request_id"] == response.headers["x-request-id"]
            assert record["execution_model"] == "process"
            assert record["status"] == job_status
            assert record["artifacts"] == []
            if delayed:
                assert manager.cancel(record["job_id"]).status == "cancelling"
        finally:
            resume.set()
            if delayed:
                setprofile(previous_profile)
        if delayed:
            settled = manager.wait(record["job_id"], timeout_seconds=time_limit(300))
            assert settled.status == "cancelled"
            assert not settled.artifacts
