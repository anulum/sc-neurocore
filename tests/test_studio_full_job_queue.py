# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio answers while every job slot and queue place is taken

"""A valid request that finds the job queue full is told so, on every route that submits a job.

Four real jobs hold the four running slots and thirty-two more wait behind them. Each route then
receives a request it would otherwise accept. The caller did nothing wrong, so the answer is
HTTP 503 with the counts, never "invalid input" or an internal error.
"""

from __future__ import annotations

import base64
import hashlib
import io
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from fastapi import FastAPI
from starlette.testclient import TestClient

from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform import (
    StudioJobContext,
    StudioJobManager,
    StudioRuntimeSettings,
    write_training_weight_checkpoint,
)
from sc_neurocore.studio.platform.jobs_admission import (
    DEFAULT_MAX_CONCURRENT_JOBS,
    DEFAULT_MAX_QUEUED_JOBS,
)
from tests.nir_file_support import write_graph
from tests.studio_candidate_support import adex_candidate
from tests.studio_compiler_support import LIF_IR_REQUEST
from tests.test_studio_fits_routes import _body as fit_request
from tools.host_limits import time_limit

_TRAINING: dict[str, Any] = {"dataset": "synthetic", "hidden": [16], "epochs": 1}
_LIF: dict[str, Any] = {
    "equations": ["dv/dt = (-v + I)/tau_m"],
    "threshold": "v > 1",
    "reset": "v = 0",
    "params": {"tau_m": 10.0},
    "init": {"v": 0.0},
}
_VERILOG = "module sc_leaf(input wire a, output wire b); assign b = a; endmodule"

#: One valid request for each kind of route that submits a job. "SOURCE" stands for a training
#: job that has published its weights, "NIR" for the bytes of a NIR file, "UPLOAD" for a
#: recording that is staged and sealed.
REQUESTS: dict[str, tuple[str, dict[str, Any]]] = {
    "training": ("/api/training/start", _TRAINING),
    "weight-restore": ("/api/studio/training/weight-restore", {"source_job_id": "SOURCE"}),
    "weight-attach": (
        "/api/studio/training/weight-restore/attach",
        {"source_job_id": "SOURCE", "config": _TRAINING},
    ),
    "analysis": (
        "/api/analysis/jobs",
        {
            "analysis": "bifurcation",
            "payload": {
                **{name: _LIF[name] for name in ("equations", "params", "init")},
                "sweep_param": "tau_m",
                "sweep_min": 5.0,
                "sweep_max": 15.0,
                "sweep_steps": 5,
                "duration": 50.0,
                "dt": 0.1,
                "current": 10.0,
            },
        },
    ),
    "model-scan": ("/api/models/scan/jobs", {}),
    "candidate": ("/api/candidates/simulate", {"candidate": adex_candidate(), "steps": 2}),
    "fit": ("/api/fits/jobs", fit_request(generations=2, population=4)),
    "equation-compile": ("/api/compile", _LIF),
    "model-compile": (
        "/api/models/compile",
        {"model_name": "SCLapicqueLIFNeuron", "q_format": "Q8.8"},
    ),
    "model-cosim": (
        "/api/models/cosim",
        {"model_name": "AdaptiveThresholdIFNeuron", "current": 1.0, "n_steps": 4},
    ),
    "equation-ir": ("/api/ir/build", LIF_IR_REQUEST),
    "nir-import": ("/api/graph/import-nir", {"content_base64": "NIR"}),
    "synthesis": ("/api/synth/run", {"verilog": _VERILOG, "target": "ice40"}),
    "synthesis-targets": ("/api/synth/multi-target", {"verilog": _VERILOG}),
    "pipeline": (
        "/api/pipeline/run",
        {"graph": {"populations": [], "projections": []}, "target": "ice40"},
    ),
    "audit-archive": ("/api/studio/audit/quarantine/archive", {}),
    "evidence-bundle": ("/api/studio/evidence/bundle", {}),
    "recording": ("/api/recordings/jobs", {"action": "inspect", "upload_id": "UPLOAD"}),
}


def _published_weights(manager: StudioJobManager) -> str:
    """Return a completed training job that published a weight checkpoint."""

    def task(context: StudioJobContext) -> dict[str, object]:
        checkpoint = write_training_weight_checkpoint(
            context,
            weights_payload=b"weights",
            config=_TRAINING,
            architecture="64->16->10",
            parameter_count=8,
            final_metrics={"val_accuracy": 0.5},
        )
        return {"training_status": "completed", "weight_checkpoint": checkpoint.to_public_dict()}

    submitted = manager.submit(kind="training", owner="studio-training", request_id=None, task=task)
    assert manager.wait(submitted.job_id, timeout_seconds=time_limit(300)).status == "completed"
    return submitted.job_id


def _sealed_recording(client: TestClient) -> dict[str, object]:
    """Stage a small array through the upload routes.

    Parameters
    ----------
    client : TestClient
        The Studio that keeps the upload.

    Returns
    -------
    dict[str, object]
        The part of a job request that names the upload.
    """
    buffer = io.BytesIO()
    np.save(buffer, np.eye(4, dtype=np.int8))
    data = buffer.getvalue()
    source = {"kind": "npy", "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    upload_id = client.post("/api/recordings/uploads", json=source).json()["upload_id"]
    url = f"/api/recordings/uploads/{upload_id}"
    client.put(url, params={"offset": 0}, content=data)
    assert client.post(f"{url}/seal").json()["sealed"] is True
    return {"upload_id": upload_id, "source": source}


@pytest.fixture(scope="module")
def full_studio(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[TestClient, str]]:
    """Yield a Studio whose running slots and queue places are taken, and a job with weights."""
    root = tmp_path_factory.mktemp("full")
    settings = StudioRuntimeSettings(
        job_root_path=str(root / "jobs"), audit_log_path=str(root / "audit" / "studio.jsonl")
    )
    release = threading.Event()

    def hold(_context: StudioJobContext) -> dict[str, object]:
        release.wait(timeout=time_limit(1800))
        return {}

    with TestClient(
        create_app(settings), base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}
    ) as client:
        manager = cast(StudioJobManager, cast(FastAPI, client.app).state.studio_job_manager)
        source = _published_weights(manager)
        holders = [
            threading.Thread(
                target=manager.submit,
                kwargs={"kind": "training", "owner": "full", "request_id": None, "task": hold},
            )
            for _ in range(DEFAULT_MAX_CONCURRENT_JOBS + DEFAULT_MAX_QUEUED_JOBS)
        ]
        try:
            for holder in holders:
                holder.start()
            deadline = time.monotonic() + time_limit(300)
            while client.get("/api/studio/jobs/status").json()["admission"]["queued"] != 32:
                assert time.monotonic() < deadline, "the queue did not fill"
                time.sleep(0.05)
            yield client, source
        finally:
            release.set()
            for holder in holders:
                holder.join(timeout=time_limit(900))


@pytest.mark.parametrize("name", REQUESTS)
def test_a_full_queue_is_named_to_the_caller(
    full_studio: tuple[TestClient, str], tmp_path: Path, name: str
) -> None:
    """The answer carries the counts of the full queue under a status that invites a retry."""
    client, source = full_studio
    path, body = REQUESTS[name]
    if "source_job_id" in body:
        body = {**body, "source_job_id": source}
    if "content_base64" in body:
        content = write_graph(tmp_path / "graph.nir").read_bytes()
        body = {**body, "content_base64": base64.b64encode(content).decode("ascii")}
    if "upload_id" in body:
        body = {**body, **_sealed_recording(client)}
    before = client.get("/api/studio/jobs/status").json()["admission"]
    response = client.post(path, json=body)
    assert response.status_code == 503, response.text
    assert response.json()["detail"] == {
        "error": "job_queue_full",
        "limit": DEFAULT_MAX_QUEUED_JOBS,
        "queued": DEFAULT_MAX_QUEUED_JOBS,
        "reason": "Studio job queue is full: 4 running, 32 queued, limit 32.",
        "running": DEFAULT_MAX_CONCURRENT_JOBS,
    }
    after = client.get("/api/studio/jobs/status").json()["admission"]
    assert after == {**before, "refused": before["refused"] + 1}
