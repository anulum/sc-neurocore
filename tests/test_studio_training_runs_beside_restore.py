# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Weight restoration beside the training runs

"""Tell the training runs of the Studio from the job that restores their weights."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import pytest

pytest.importorskip("fastapi", reason="Studio API tests require FastAPI")
pytest.importorskip("torch", reason="Studio training requires PyTorch")

from starlette.testclient import TestClient

from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform import StudioRuntimeSettings
from tools.host_limits import time_limit

_RUN = {"dataset": "synthetic", "epochs": 1, "batch_size": 32, "timesteps": 4}


def _finished(client: TestClient, job_id: str) -> None:
    """Wait until a run has completed."""
    deadline = time.monotonic() + time_limit(1800)
    status = ""
    while time.monotonic() < deadline and status not in {"completed", "failed", "stopped"}:
        time.sleep(0.2)
        status = client.get(f"/api/training/status/{job_id}").json()["status"]
    assert status == "completed"


def test_a_restoration_is_no_training_run(tmp_path: Path) -> None:
    """A run and its warm start are listed; the job that verified the weights is not."""
    settings = StudioRuntimeSettings(
        job_root_path=str(tmp_path / "jobs"),
        audit_log_path=str(tmp_path / "audit" / "studio.jsonl"),
    )
    app = create_app(settings)
    with TestClient(app, base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}) as client:
        source = client.post("/api/training/start", json=_RUN).json()["job_id"]
        _finished(client, source)
        restored = client.post(
            "/api/studio/training/weight-restore", json={"source_job_id": source}
        )
        assert restored.status_code == 200, restored.text
        restoration = restored.json()["job_id"]
        attached = client.post(
            "/api/studio/training/weight-restore/attach",
            json={"source_job_id": source, "config": _RUN},
        ).json()["job_id"]
        _finished(client, attached)

        rows: list[dict[str, Any]] = client.get("/api/training/jobs").json()
        assert {row["job_id"] for row in rows} == {source, attached}
        assert all(row["config"]["dataset"] == "synthetic" for row in rows)

        for refused in (
            client.get(f"/api/training/status/{restoration}"),
            client.get(f"/api/training/checkpoint/{restoration}"),
            client.post("/api/training/stop", json={"job_id": restoration}),
        ):
            assert refused.status_code == 404
            assert refused.json()["detail"] == f"Job {restoration} not found"
        frame = client.get(f"/api/training/stream/{restoration}").text
        assert json.loads(frame.removeprefix("data: "))["data"] == {"message": "Job not found"}
        live = client.post(
            "/api/studio/training/weight-restore/attach/live",
            json={"source_job_id": source, "target_job_id": restoration},
        )
        assert (live.status_code, live.json()["detail"]) == (404, "training_job_not_found")

        record = client.get(f"/api/studio/jobs/{restoration}").json()
        assert (record["kind"], record["status"]) == ("training", "completed")
