# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Studio training weight-restore endpoint tests

"""Tests for the admin training weight-restore materialization endpoint."""

from __future__ import annotations

import hashlib
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from io import BytesIO
from pathlib import Path
from typing import cast

import pytest
from fastapi import FastAPI
from pydantic import JsonValue
from starlette.testclient import TestClient

from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform import (
    STUDIO_TRAINING_TORCH_STATE_DICT_SCHEMA_VERSION,
    StudioJobContext,
    StudioJobManager,
    StudioRuntimeSettings,
    write_training_weight_checkpoint,
)
from sc_neurocore.studio.platform.jobs_failures import GENERIC_JOB_FAILURE
from sc_neurocore.studio.platform.training_weights import (
    TRAINING_WEIGHT_ARTIFACT_PATH,
    TRAINING_WEIGHT_METADATA_ARTIFACT_PATH,
)
from tools.host_limits import time_limit

_CONFIG = {"dataset": "synthetic", "epochs": 2}


def _build_client(tmp_path: Path) -> TestClient:
    """Return a TestClient backed by a durable Studio job root."""
    settings = StudioRuntimeSettings(
        job_root_path=str(tmp_path / "jobs"),
        audit_log_path=str(tmp_path / "audit" / "studio.jsonl"),
        job_default_timeout_seconds=time_limit(900),
    )
    app = create_app(settings)
    return TestClient(app, base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"})


def _job_manager(client: TestClient) -> StudioJobManager:
    """Return the app-local Studio job manager."""
    return cast(StudioJobManager, cast(FastAPI, client.app).state.studio_job_manager)


def _torch_weights_bytes(config: dict[str, object] | None = None) -> bytes:
    """Return a portable torch checkpoint payload like the Training Monitor."""
    torch = pytest.importorskip("torch")
    payload = {
        "config": dict(config or _CONFIG),
        "final_metrics": {"train_accuracy": 0.75},
        "model_info": {"architecture": "64->10"},
        "model_state_dict": {
            "fc.weight": torch.zeros(2, 3),
            "fc.bias": torch.zeros(2),
        },
        "schema_version": STUDIO_TRAINING_TORCH_STATE_DICT_SCHEMA_VERSION,
    }
    buffer = BytesIO()
    torch.save(payload, buffer)
    return buffer.getvalue()


def _submit_training_source(
    manager: StudioJobManager,
    *,
    weights_bytes: bytes,
    config: dict[str, object],
    publish_weights: bool = True,
) -> str:
    """Submit a completed training job that publishes weight artifacts."""

    def task(context: StudioJobContext) -> dict[str, object]:
        weight_checkpoint: dict[str, JsonValue] | None = None
        if publish_weights:
            weight_checkpoint = write_training_weight_checkpoint(
                context,
                weights_payload=weights_bytes,
                config=config,
                architecture="64->10",
                parameter_count=8,
                final_metrics={"train_accuracy": 0.75},
            ).to_public_dict()
        return {
            "training_status": "completed",
            "final_metrics": {"train_accuracy": 0.75},
            "weight_checkpoint": weight_checkpoint,
        }

    return _complete_training(manager, task)


def _complete_training(
    manager: StudioJobManager, task: Callable[[StudioJobContext], dict[str, object]]
) -> str:
    """Run ``task`` as a training job to its end and return the id of the job."""
    submitted = manager.submit(
        kind="training",
        owner="studio-training",
        request_id="req-train",
        task=task,
    )
    completed = manager.wait(submitted.job_id, timeout_seconds=time_limit(300))
    assert completed.status == "completed"
    return completed.job_id


def restore_and_name_the_imports_of_the_worker(root: Path) -> None:
    """Restore weights in a Studio of this process, whose workers list what they import."""
    client = _build_client(root)
    source_job_id = _submit_training_source(
        _job_manager(client), weights_bytes=_torch_weights_bytes(), config=_CONFIG
    )
    os.environ["PYTHONPROFILEIMPORTTIME"] = "1"
    response = client.post(
        "/api/studio/training/weight-restore", json={"source_job_id": source_job_id}
    )
    assert response.status_code == 200, response.text


def test_the_restore_worker_loads_no_web_router(tmp_path: Path) -> None:
    """The worker reads the weights without the web framework or the routes of the service."""
    pytest.importorskip("torch")
    root = Path(__file__).resolve().parents[1]
    program = (
        "import pathlib, sys; "
        "from tests.test_studio_training_weight_restore import "
        "restore_and_name_the_imports_of_the_worker as restore; "
        "restore(pathlib.Path(sys.argv[1]))"
    )
    finished = subprocess.run(
        [sys.executable, "-c", program, str(tmp_path)],
        cwd=root,
        env={**os.environ, "PYTHONPATH": os.pathsep.join([str(root / "src"), str(root)])},
        capture_output=True,
        text=True,
        check=False,
        timeout=time_limit(120),
    )
    assert finished.returncode == 0, finished.stderr

    imported = {
        line.rsplit("|", 1)[-1].strip()
        for line in finished.stderr.splitlines()
        if line.startswith("import time:") and "|" in line
    }
    router_imports = imported - {"sc_neurocore.studio.api.training_weight_jobs"}
    assert not {
        name
        for name in router_imports
        if name.startswith(("fastapi.", "sc_neurocore.studio.api.")) or name == "fastapi"
    }
    assert "sc_neurocore.studio.platform.training_weight_loader" in imported


def test_weight_restore_materializes_completed_training_job(tmp_path: Path) -> None:
    """The answer names the verified weights and the job that restored them."""
    pytest.importorskip("torch")
    client = _build_client(tmp_path)
    manager = _job_manager(client)
    weights_bytes = _torch_weights_bytes()
    source_job_id = _submit_training_source(
        manager,
        weights_bytes=weights_bytes,
        config=_CONFIG,
    )

    response = client.post(
        "/api/studio/training/weight-restore",
        json={"source_job_id": source_job_id},
    )

    assert response.status_code == 200, response.text
    body = response.json()
    record = manager.record(body["job_id"])
    assert record.execution_model == "process"
    assert record.owner == "studio-training-restore"
    assert record.request_id == response.headers["x-request-id"]
    assert body["schema_version"] == "studio.training.weight-restore.v1"
    assert body["evidence_classification"] == "training"
    assert body["status"] == "completed"
    assert body["source_job_id"] == source_job_id
    assert body["source_status"] == "completed"
    materialization = body["materialization"]
    assert materialization["schema_version"] == "studio.training.weight-materialization.v1"
    assert materialization["loaded_key_count"] == 2
    assert materialization["weights_sha256"] == hashlib.sha256(weights_bytes).hexdigest()
    artifact_paths = [artifact["relative_path"] for artifact in body["artifacts"]]
    assert "training/weight-restore.json" in artifact_paths


def test_weight_restore_rejects_unknown_job(tmp_path: Path) -> None:
    """Endpoint returns 404 for an unknown source training job."""
    client = _build_client(tmp_path)

    response = client.post(
        "/api/studio/training/weight-restore",
        json={"source_job_id": "sj_missing"},
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "training_job_not_found"


def test_weight_restore_rejects_digest_valid_unloadable_checkpoint(tmp_path: Path) -> None:
    """A sealed non-checkpoint must fail in the real worker without evidence."""
    pytest.importorskip("torch")
    with _build_client(tmp_path) as client:
        manager = _job_manager(client)
        source_job_id = _submit_training_source(
            manager, weights_bytes=b"not a torch checkpoint", config=_CONFIG
        )
        response = client.post(
            "/api/studio/training/weight-restore", json={"source_job_id": source_job_id}
        )
        assert response.status_code == 500
        jobs = [job for job in manager.list_records() if job.job_id != source_job_id]
        assert len(jobs) == 1
        assert response.json()["detail"] == {
            "error": "studio_job_failed",
            "message": "Training weight payload could not be deserialized.",
            "job_id": jobs[0].job_id,
        }
        assert jobs[0].execution_model == "process"
        assert jobs[0].status == "failed"
        assert jobs[0].result is None
        assert not jobs[0].artifacts


def test_weight_restore_keeps_a_private_reason_private(tmp_path: Path) -> None:
    """A failure without public words, here metadata nested too deeply, keeps its text."""
    pytest.importorskip("torch")
    weights_bytes = _torch_weights_bytes()
    with _build_client(tmp_path) as client:
        manager = _job_manager(client)
        stored = manager.record(
            _submit_training_source(manager, weights_bytes=weights_bytes, config=_CONFIG)
        )
        assert stored.result is not None
        checkpoint = stored.result["weight_checkpoint"]
        assert isinstance(checkpoint, dict)

        def task(context: StudioJobContext) -> dict[str, object]:
            metadata = context.write_artifact(
                TRAINING_WEIGHT_METADATA_ARTIFACT_PATH, "[" * 200_000 + "]" * 200_000
            )
            weights = context.write_artifact(TRAINING_WEIGHT_ARTIFACT_PATH, weights_bytes)
            entries = {
                "metadata_artifact": metadata.to_public_dict(),
                "weights_artifact": weights.to_public_dict(),
            }
            return {"training_status": "completed", "weight_checkpoint": {**checkpoint, **entries}}

        source_job_id = _complete_training(manager, task)
        response = client.post(
            "/api/studio/training/weight-restore", json={"source_job_id": source_job_id}
        )
        assert response.status_code == 500
        failed = manager.record(response.json()["detail"]["job_id"])
        assert failed.error is not None
        assert failed.error not in response.text
        assert response.json()["detail"] == {
            "error": "studio_job_failed",
            "message": GENERIC_JOB_FAILURE,
            "job_id": failed.job_id,
        }


def _kill_worker(client: TestClient, job_id: str) -> None:
    """End the worker of the job the way the kernel does when memory runs out."""
    workers: list[int] = []
    deadline = time.monotonic() + time_limit(30)
    while not workers and time.monotonic() < deadline:
        for process in Path("/proc").glob("[0-9]*"):
            with suppress(FileNotFoundError, ProcessLookupError):
                if job_id in (process / "cmdline").read_text(errors="replace"):
                    workers.append(int(process.name))
        time.sleep(0.01)
    (worker,) = workers
    os.kill(worker, signal.SIGKILL)


def _cancel_job(client: TestClient, job_id: str) -> None:
    """Cancel the job through the service."""
    assert client.post(f"/api/studio/jobs/{job_id}/cancel").status_code == 200


@pytest.mark.skipif(sys.platform != "linux", reason="finds the worker in the process table")
@pytest.mark.parametrize(
    ("end", "message"),
    [
        (_kill_worker, "Studio process worker did not write a result."),
        (_cancel_job, "Studio job ended as cancelled."),
    ],
)
def test_weight_restore_says_how_its_job_ended(
    tmp_path: Path, end: Callable[[TestClient, str], None], message: str
) -> None:
    """A restore whose worker is killed or cancelled answers with the reason of the job."""
    pytest.importorskip("torch")
    with _build_client(tmp_path) as client, ThreadPoolExecutor(1) as requests:
        manager = _job_manager(client)
        source_job_id = _submit_training_source(
            manager, weights_bytes=_torch_weights_bytes(), config=_CONFIG
        )
        answer = requests.submit(
            client.post,
            "/api/studio/training/weight-restore",
            json={"source_job_id": source_job_id},
        )
        running: list[str] = []
        deadline = time.monotonic() + time_limit(30)
        while not running and time.monotonic() < deadline:
            running = [
                job.job_id
                for job in manager.list_records()
                if job.job_id != source_job_id and job.status == "running"
            ]
            time.sleep(0.01)
        (job_id,) = running
        end(client, job_id)
        response = answer.result(timeout=time_limit(60.0))

    assert response.status_code == 500
    assert response.json()["detail"] == {
        "error": "studio_job_failed",
        "message": message,
        "job_id": job_id,
    }


def test_weight_restore_rejects_job_without_weights(tmp_path: Path) -> None:
    """Endpoint returns 409 when the training job published no weights."""
    client = _build_client(tmp_path)
    manager = _job_manager(client)
    source_job_id = _submit_training_source(
        manager,
        weights_bytes=b"",
        config=_CONFIG,
        publish_weights=False,
    )

    response = client.post(
        "/api/studio/training/weight-restore",
        json={"source_job_id": source_job_id},
    )

    assert response.status_code == 409
    assert response.json()["detail"] == "training_weight_checkpoint_unavailable"


def test_weight_restore_rejects_config_digest_mismatch(tmp_path: Path) -> None:
    """Endpoint returns 422 when the expected config digest does not match."""
    pytest.importorskip("torch")
    client = _build_client(tmp_path)
    manager = _job_manager(client)
    source_job_id = _submit_training_source(
        manager,
        weights_bytes=_torch_weights_bytes(),
        config=_CONFIG,
    )

    response = client.post(
        "/api/studio/training/weight-restore",
        json={"source_job_id": source_job_id, "expected_config_sha256": "0" * 64},
    )

    assert response.status_code == 422


def test_weight_restore_evidence_feeds_evidence_bundle(tmp_path: Path) -> None:
    """Restore evidence is accepted by the admin evidence bundle endpoint."""
    pytest.importorskip("torch")
    client = _build_client(tmp_path)
    manager = _job_manager(client)
    source_job_id = _submit_training_source(
        manager,
        weights_bytes=_torch_weights_bytes(),
        config=_CONFIG,
    )
    restore = client.post(
        "/api/studio/training/weight-restore",
        json={"source_job_id": source_job_id},
    ).json()
    restore_evidence = {
        key: value for key, value in restore.items() if key not in {"job_id", "artifacts"}
    }

    bundle = client.post(
        "/api/studio/evidence/bundle",
        json={"weight_restore_results": [restore_evidence], "include_audit": False},
    )

    assert bundle.status_code == 200, bundle.text
    entries = bundle.json()["manifest"]["entries"]
    restore_entries = [
        entry for entry in entries if entry["type"] == "training_weight_restore_result"
    ]
    assert len(restore_entries) == 1
    assert restore_entries[0]["evidence_classification"] == "training"
