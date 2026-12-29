# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Studio training endpoints

"""Focused suite: TestTrainingEndpoints from former test_studio_training.py."""

from __future__ import annotations

from importlib.util import find_spec

from sc_neurocore.studio.platform.jobs_ledger import StudioJobLedger
from sc_neurocore.studio.training_contract import resolve_training_config
from pathlib import Path
from typing import cast
import time
from tests.studio_training_handoff import returning_training
from tools.host_limits import time_limit
from tests.studio_training_support import (
    StudioJobCancelled,
    StudioJobContext,
    StudioJobManager,
    StudioRuntimeSettings,
    TestClient,
    create_app,
)
from tests.studio_training_support import client as client


class TestTrainingEndpoints:
    """Training job creation, cancellation, status and platform registration."""

    def test_start_endpoint(self, client: TestClient) -> None:
        """Return a registered job identifier when training starts."""
        r = client.post(
            "/api/training/start",
            json={"epochs": 1, "dataset": "synthetic", "batch_size": 32},
        )
        assert r.status_code == 200
        data = r.json()
        assert "job_id" in data
        assert data["job_id"].startswith("sj_")

    def test_stop_endpoint_requires_job_id(self, client: TestClient) -> None:
        """Require a job identifier before attempting cancellation."""
        r = client.post("/api/training/stop", json={})
        assert r.status_code == 422

    def test_stop_endpoint(self, client: TestClient) -> None:
        """Accept cancellation of an existing training job."""
        start = client.post(
            "/api/training/start",
            json={"epochs": 50, "dataset": "synthetic"},
        )
        job_id = start.json()["job_id"]
        r = client.post("/api/training/stop", json={"job_id": job_id})
        assert r.status_code == 200

    def test_stop_endpoint_reports_a_run_that_already_finished(self, client: TestClient) -> None:
        """Pressing Stop on a run that just finished is not a server error.

        Under load the run reaches a terminal state between the operator
        reading the page and the request arriving; the stop path used to
        propagate the ledger's refusal as HTTP 500.
        """
        start = client.post(
            "/api/training/start",
            json={"epochs": 1, "dataset": "synthetic", "batch_size": 32, "timesteps": 4},
        )
        job_id = start.json()["job_id"]
        deadline = time.monotonic() + time_limit(1800)
        status = ""
        while time.monotonic() < deadline:
            status = client.get(f"/api/training/status/{job_id}").json().get("status", "")
            if status in {"completed", "failed", "stopped"}:
                break
            time.sleep(0.2)
        assert status in {"completed", "failed", "stopped"}, status

        stopped = client.post("/api/training/stop", json={"job_id": job_id})

        assert stopped.status_code == 200
        body = stopped.json()
        assert body["job_id"] == job_id
        assert body["status"] != "stopping"

    def test_stop_endpoint_reads_retained_record_without_proxy(self, tmp_path: Path) -> None:
        """Read the actual files of a durable run without its original proxy or config."""
        settings = StudioRuntimeSettings(
            job_root_path=str(tmp_path / "jobs"),
            audit_log_path=str(tmp_path / "audit.jsonl"),
            job_default_timeout_seconds=time_limit(900),
        )
        base = "http://127.0.0.1"
        headers = {"sec-fetch-site": "none"}
        first = create_app(settings)
        with TestClient(first, base_url=base, headers=headers):
            manager = cast(StudioJobManager, first.state.studio_job_manager)
            with returning_training(manager, "studio-training") as job:
                assert manager.record(job).training_config is None
            record = manager.record(job)
            expected = "completed" if find_spec("torch") is not None else "failed"
            assert record.status == expected
            files = [item.to_public_dict() for item in record.artifacts]
            assert "training/status.json" in {item["relative_path"] for item in files}

        with TestClient(create_app(settings), base_url=base, headers=headers) as restarted:
            response = restarted.post("/api/training/stop", json={"job_id": job})
            assert response.status_code == 200
            assert response.json() == {"job_id": job, "status": expected}
            listed = restarted.get("/api/training/jobs")
            assert listed.status_code == 200
            assert listed.json() == [
                {"job_id": job, "status": expected, "config": None, "artifacts": files}
            ]
            selected = restarted.get(f"/api/training/status/{job}")
            assert selected.status_code == 200
            assert selected.json()["artifacts"] == files

    def test_stop_endpoint_maps_retained_cancelled_to_stopped(self, tmp_path: Path) -> None:
        """The public Stop route never leaks the platform's cancelled status."""
        settings = StudioRuntimeSettings(job_root_path=str(tmp_path / "jobs"))
        app = create_app(settings)
        manager = cast(StudioJobManager, app.state.studio_job_manager)

        def cancelled(_context: StudioJobContext) -> dict[str, object]:
            """Raise the cancellation an operator would cause."""
            raise StudioJobCancelled("operator cancelled")

        submitted = manager.submit(
            kind="training", owner="studio-training", request_id=None, task=cancelled
        )
        assert manager.wait(submitted.job_id, timeout_seconds=time_limit(300)).status == "cancelled"
        restarted = TestClient(
            create_app(settings), base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}
        )

        response = restarted.post("/api/training/stop", json={"job_id": submitted.job_id})

        assert response.status_code == 200
        assert response.json() == {"job_id": submitted.job_id, "status": "stopped"}

    def test_stop_endpoint_keeps_unknown_record_uncertain(self, tmp_path: Path) -> None:
        """An unknown worker cannot be reported as cooperatively stopping."""
        settings = StudioRuntimeSettings(job_root_path=str(tmp_path / "jobs"))
        app = create_app(settings)
        ledger = StudioJobLedger(root=tmp_path / "jobs")
        created = ledger.create(
            job_id="sj_0000000000000001",
            kind="training",
            actor="studio-training",
            workspace="default",
            request_id=None,
            idempotency_key=None,
            experiment_sha256=None,
            admission=None,
            execution_model="process",
        ).record
        ledger.transition(created.job_id, "unknown", reason="worker liveness uncertain")
        ledger.close()
        client = TestClient(app, base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"})

        response = client.post("/api/training/stop", json={"job_id": created.job_id})

        assert response.status_code == 200
        assert response.json() == {"job_id": created.job_id, "status": "unknown"}
        status = client.get(f"/api/training/status/{created.job_id}").json()
        assert status["status"] == "unknown"
        assert status["artifacts"] is None
        assert client.get("/api/training/jobs").json()[0]["artifacts"] is None

    def test_status_endpoint(self, client: TestClient) -> None:
        """Return the current status of an existing training job."""
        start = client.post(
            "/api/training/start",
            json={"epochs": 1, "dataset": "synthetic"},
        )
        job_id = start.json()["job_id"]
        r = client.get(f"/api/training/status/{job_id}")
        assert r.status_code == 200
        data = r.json()
        assert data["job_id"] == job_id

    def test_status_nonexistent(self, client: TestClient) -> None:
        """Report an absent training job through the status route."""
        r = client.get("/api/training/status/nonexistent")
        assert r.status_code == 404

    def test_restarted_training_reports_interrupted_record(self, tmp_path: Path) -> None:
        """Restarted HTTP status and list expose an interrupted durable run."""
        root = tmp_path / "jobs"
        ledger = StudioJobLedger(root=root)
        config = resolve_training_config({"epochs": 1}).to_public_dict()
        created = ledger.create(
            job_id="sj_0000000000000001",
            kind="training",
            actor="studio-training",
            workspace="default",
            request_id=None,
            idempotency_key=None,
            experiment_sha256=None,
            admission=None,
            execution_model="process",
            training_config=config,
        ).record
        ledger.transition(created.job_id, "interrupted", reason="supervisor exited")
        ledger.close()
        app = create_app(StudioRuntimeSettings(job_root_path=str(root)))
        restarted = TestClient(app, base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"})

        status = restarted.get(f"/api/training/status/{created.job_id}")
        listed = restarted.get("/api/training/jobs")

        assert status.status_code == 200
        assert status.json()["status"] == "interrupted"
        assert status.json()["artifacts"] == []
        assert listed.status_code == 200
        assert listed.json() == [
            {"job_id": created.job_id, "status": "interrupted", "config": config, "artifacts": []}
        ]

    def test_jobs_endpoint(self, client: TestClient) -> None:
        """Return the training-job collection through the jobs route."""
        r = client.get("/api/training/jobs")
        assert r.status_code == 200
        assert isinstance(r.json(), list)

    def test_training_endpoint_registers_platform_job(self, tmp_path: Path) -> None:
        """Persist the training job in the configured platform job store."""
        job_root = tmp_path / "jobs"
        settings = StudioRuntimeSettings(
            job_root_path=str(job_root),
            job_default_timeout_seconds=time_limit(120),
        )
        app = create_app(settings)
        client = TestClient(app, base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"})
        r = client.post(
            "/api/training/start",
            json={"epochs": 1, "dataset": "synthetic", "batch_size": 32},
        )
        assert r.status_code == 200
        job_id = r.json()["job_id"]

        manager = cast(StudioJobManager, app.state.studio_job_manager)
        records = manager.list_records()

        assert any(record.job_id == job_id and record.kind == "training" for record in records)
        expected = resolve_training_config(
            {"epochs": 1, "dataset": "synthetic", "batch_size": 32}
        ).to_public_dict()
        assert manager.record(job_id).training_config == expected
        restarted = TestClient(
            create_app(settings), base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}
        ).get("/api/training/jobs")
        assert restarted.status_code == 200
        assert any(
            row["job_id"] == job_id and row["config"] == expected for row in restarted.json()
        )
        assert (job_root / job_id / ".studio_process_payload.json").is_file()
