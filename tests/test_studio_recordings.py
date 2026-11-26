# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Recording custody and the real Studio worker

"""Exercise staged recordings through the HTTP routes and shipped worker."""

from __future__ import annotations

import hashlib
import io
import json
import time
import wave
from collections.abc import Iterator
from pathlib import Path
from threading import Event
from typing import Any

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform.jobs_context import StudioJobContext
from sc_neurocore.studio.platform.jobs_models import StudioJobRefused
from sc_neurocore.studio.platform.recording_limits import RecordingLimits
from sc_neurocore.studio.platform.settings import StudioRuntimeSettings
from sc_neurocore.studio.recording_job import run_recording_job
from sc_neurocore.studio.recording_request import (
    RECORDING_TASK_PATH,
    RecordingRequest,
    RecordingTask,
)
from tests.test_studio_graph_jobs import graph, terminal_record

_UPLOADS = "/api/recordings/uploads"
_JOBS = "/api/recordings/jobs"


@pytest.fixture
def client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> Iterator[TestClient]:
    """Run the installed job service against test-owned durable storage."""
    monkeypatch.setenv("SC_NEUROCORE_STUDIO_PROJECT_ROOT", str(tmp_path / "projects"))
    app = create_app(
        StudioRuntimeSettings(
            enforce_route_policies=True,
            recording_limits=getattr(request, "param", RecordingLimits()),
            job_root_path=str(tmp_path / "jobs"),
            audit_log_path=str(tmp_path / "audit.jsonl"),
            benchmark_databank_path=str(tmp_path / "benchmarks.jsonl"),
        )
    )
    headers = {"sec-fetch-site": "none", "x-studio-principal": "alice"}
    with TestClient(app, base_url="http://127.0.0.1", headers=headers) as session:
        yield session


def _begin(client: TestClient, data: bytes, kind: str) -> tuple[str, dict[str, str | int]]:
    """Open an upload through the real actor-owned API."""
    source: dict[str, str | int] = {
        "kind": kind,
        "size": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }
    reply = client.post(_UPLOADS, json=source)
    assert reply.status_code == 201, reply.text
    return str(reply.json()["upload_id"]), source


def _upload(client: TestClient, data: bytes, kind: str) -> tuple[str, dict[str, str | int]]:
    """Transfer a recording using the service's advertised chunk size."""
    catalogue = client.get("/api/recordings/catalogue").json()
    upload_id, declaration = _begin(client, data, kind)
    base = f"{_UPLOADS}/{upload_id}"
    chunk_bytes = int(catalogue["chunk_bytes"])
    for offset in range(0, len(data), chunk_bytes):
        part = data[offset : offset + chunk_bytes]
        reply = client.put(base, params={"offset": offset}, content=part)
        assert reply.status_code == 200, reply.text
        assert reply.json()["offset"] == offset + len(part)
    assert client.post(base + "/seal").json()["sealed"] is True
    return upload_id, declaration


def _terminal(client: TestClient, spec: dict[str, object]) -> dict[str, Any]:
    """Submit a real supervised job and wait for its terminal receipt."""
    reply = client.post(_JOBS, json=spec)
    assert reply.status_code == 202, reply.text
    job: dict[str, Any] = reply.json()
    deadline = time.monotonic() + 30
    while job["status"] in {"pending", "running"} and time.monotonic() < deadline:
        time.sleep(0.05)
        observed = client.get(f"{_JOBS}/{job['job_id']}")
        assert observed.status_code == 200, observed.text
        job = observed.json()
    assert job["status"] in {"completed", "cancelled", "failed", "timed_out"}, job
    return job


def _completed(client: TestClient, spec: dict[str, object]) -> dict[str, Any]:
    """Require a successful supervised recording job."""
    job = _terminal(client, spec)
    assert job["status"] == "completed", job
    return job


def test_recording_encode_download_and_reopen_as_verified_export(client: TestClient) -> None:
    """Preserve a multi-chunk source and final partial frame across real jobs."""
    samples = np.zeros((2051, 256), dtype=np.int8)
    samples[::17, ::13] = 1
    buffer = io.BytesIO()
    np.save(buffer, samples)
    upload_id, source = _upload(client, buffer.getvalue(), "npy")

    encoded = _completed(
        client,
        {
            "action": "encode",
            "source": source,
            "upload_id": upload_id,
            "codec": "aer",
            "backend": "python",
            "frame_rows": 512,
            "sample_rate_hz": 1000,
        },
    )
    assert encoded["result"]["frames"] == 5
    assert encoded["result"]["encode_backend"] == "python"
    assert encoded["result"]["sample_rate_hz"] == 1000
    url = f"{_JOBS}/{encoded['job_id']}"
    foreign = {"x-studio-principal": "bob"}
    for response in (
        client.get(url, headers=foreign),
        client.post(url + "/cancel", headers=foreign),
    ):
        assert response.status_code == 404, response.text
        assert response.json()["detail"] == "Recording job not found."
    download = url + "/artifact"
    assert client.get(download, headers=foreign).status_code == 404
    status = client.get(url)
    assert status.status_code == 200, status.text
    assert status.json()["status"] == "completed"
    cancel = client.post(url + "/cancel")
    assert cancel.status_code == 200, cancel.text
    assert cancel.json()["status"] == "completed"
    artifact = client.get(download)
    assert artifact.status_code == 200, artifact.text
    assert 0 < len(artifact.content) <= client.get("/api/recordings/catalogue").json()["max_bytes"]
    assert (
        hashlib.sha256(artifact.content).hexdigest() == artifact.headers["x-studio-artifact-sha256"]
    )

    upload_id, source = _upload(client, artifact.content, "sc-codec")
    reopened = _completed(
        client, {"action": "export", "source": source, "upload_id": upload_id, "backend": "python"}
    )
    output = client.get(f"{_JOBS}/{reopened['job_id']}/artifact")
    assert output.status_code == 200, output.text
    with np.load(io.BytesIO(output.content), allow_pickle=False) as archive:
        assert len(archive.files) == 1
        np.testing.assert_array_equal(archive[archive.files[0]], samples)


def test_recording_routes_refuse_an_owned_graph_job(client: TestClient) -> None:
    """Keep the recording routes confined to authenticated recording jobs."""
    submission = client.post("/api/graph/jobs", json=graph())
    assert submission.status_code == 200, submission.text
    graph_job = submission.json()
    recording = f"{_JOBS}/{graph_job['job_id']}"
    for response in (client.get(recording), client.post(recording + "/cancel")):
        assert response.status_code == 404, response.text
        assert response.json()["detail"] == "Recording job not found."
    artifact = client.get(recording + "/artifact")
    assert artifact.status_code == 404, artifact.text
    assert artifact.json()["detail"] == "Recording or upload not found."
    assert terminal_record(client, graph_job["status_route"])["status"] == "completed"


def test_recording_spike_mode_exports_only_its_decoded_fields(client: TestClient) -> None:
    """Expose the spike mask through preview and export without a reconstructed waveform."""
    samples = np.zeros((1033, 2), dtype="<i2")
    samples[48::89, 0] = 28_000
    samples[76::101, 1] = -27_000
    wav = io.BytesIO()
    with wave.open(wav, "wb") as stream:
        stream.setparams((2, 2, 24_000, len(samples), "NONE", "not compressed"))
        stream.writeframes(samples.tobytes())
    upload_id, source = _upload(client, wav.getvalue(), "wav")
    encoded = _completed(
        client,
        {
            "action": "encode",
            "source": source,
            "upload_id": upload_id,
            "codec": "waveform",
            "variant": "spike",
            "backend": "python",
            "frame_rows": 256,
        },
    )
    result = encoded["result"]
    assert result["sample_rate_hz"] == 24_000
    assert result["frames"] == 5
    assert [field["name"] for field in result["fields"]] == ["spikes"]
    assert set(result["preview"]) == {"spikes"}
    artifact = client.get(f"{_JOBS}/{encoded['job_id']}/artifact")
    assert artifact.status_code == 200, artifact.text
    upload_id, source = _upload(client, artifact.content, "sc-codec")
    decoded = _completed(
        client, {"action": "export", "upload_id": upload_id, "source": source, "backend": "python"}
    )
    archive = client.get(f"{_JOBS}/{decoded['job_id']}/artifact")
    assert archive.status_code == 200, archive.text
    with np.load(io.BytesIO(archive.content), allow_pickle=False) as data:
        assert data.files == ["spikes"]
        assert data["spikes"].shape == samples.shape
        assert data["spikes"].dtype == np.int8
        np.testing.assert_array_equal(data["spikes"][:32], result["preview"]["spikes"])


def test_staged_recording_accepts_only_owned_idempotent_chunks(client: TestClient) -> None:
    """Reject another actor, conflicting retries, and an incorrect declared digest."""
    upload_id, source = _begin(client, b"validated recording", "npy")
    url = f"{_UPLOADS}/{upload_id}"
    foreign = {"x-studio-principal": "bob"}
    assert client.put(url, params={"offset": 0}, content=b"bad", headers=foreign).status_code == 404
    assert client.post(url + "/seal", headers=foreign).status_code == 404
    assert client.post(url + "/seal").status_code == 409
    first = client.put(url, params={"offset": 0}, content=b"bad")
    assert first.status_code == 200
    resent = client.put(url, params={"offset": 0}, content=b"bad")
    assert resent.status_code == 200
    assert first.json() == resent.json()
    assert client.put(url, params={"offset": 0}, content=b"end").status_code == 409
    assert client.put(url, params={"offset": 6}, content=b"bad").status_code == 409
    assert client.put(url, params={"offset": 3}, content=b"idated recording").status_code == 200
    assert client.post(url + "/seal").status_code == 409
    assert client.delete(url).status_code == 404
    assert (
        client.post(
            _JOBS, json={"action": "inspect", "source": source, "upload_id": upload_id}
        ).status_code
        == 404
    )


def test_recording_corruption_discards_preview_and_export(client: TestClient) -> None:
    """Refuse a framed file with a wrong final digest before publishing output."""
    buffer = io.BytesIO()
    np.save(buffer, np.eye(64, dtype=np.int8))
    upload_id, source = _upload(client, buffer.getvalue(), "npy")
    encoded = _completed(
        client,
        {
            "action": "encode",
            "source": source,
            "upload_id": upload_id,
            "codec": "aer",
            "backend": "python",
            "frame_rows": 11,
        },
    )
    original = client.get(f"{_JOBS}/{encoded['job_id']}/artifact")
    assert original.status_code == 200
    corrupt = original.content[:-1] + bytes([original.content[-1] ^ 1])
    upload_id, source = _upload(client, corrupt, "sc-codec")
    refused = _terminal(
        client, {"action": "export", "source": source, "upload_id": upload_id, "backend": "python"}
    )
    assert refused["status"] == "failed"
    assert refused["result"] is None
    assert refused["artifacts"] == []
    assert client.get(f"{_JOBS}/{refused['job_id']}/artifact").status_code == 409


def test_recording_open_refuses_declaration_above_bound(client: TestClient) -> None:
    """Apply the dedicated upload limit before allocating any recording bytes."""
    catalogue = client.get("/api/recordings/catalogue").json()
    response = client.post(
        _UPLOADS,
        json={"kind": "npy", "size": catalogue["max_bytes"] + 1, "sha256": "0" * 64},
    )
    assert response.status_code == 413


@pytest.mark.parametrize("client", [RecordingLimits(max_bytes=1200)], indirect=True)
def test_worker_refuses_export_container_over_output_limit(
    client: TestClient, tmp_path: Path
) -> None:
    """Enforce the completed archive size after its decoded data pass the bounds."""
    buffer = io.BytesIO()
    np.save(buffer, np.zeros((500, 2), dtype=np.int8))
    upload, source = _upload(client, buffer.getvalue(), "npy")
    encoded = _completed(
        client,
        {
            "action": "encode",
            "codec": "aer",
            "backend": "python",
            "upload_id": upload,
            "source": source,
        },
    )
    packed = client.get(f"{_JOBS}/{encoded['job_id']}/artifact")
    assert packed.status_code == 200, packed.text
    upload, source = _upload(client, packed.content, "sc-codec")
    exported = _terminal(
        client, {"action": "export", "backend": "python", "upload_id": upload, "source": source}
    )
    assert exported["status"] == "failed", exported
    reply = tmp_path / "jobs" / exported["job_id"] / ".studio_process_result.json"
    assert (
        json.loads(reply.read_text())["error"]
        == "Recording result exceeds its configured size limit."
    )
    assert exported["artifacts"] == []
    assert client.get(f"{_JOBS}/{exported['job_id']}/artifact").status_code == 409


def test_recording_worker_refuses_missing_confined_source(tmp_path: Path) -> None:
    """Run the registered task against a workspace that lost its staged file."""
    source = RecordingRequest.model_validate(
        {
            "upload_id": "0" * 48,
            "action": "inspect",
            "source": {"kind": "npy", "size": 3, "sha256": hashlib.sha256(b"npy").hexdigest()},
        }
    )
    task = RecordingTask(request=source, max_bytes=1200)
    context = StudioJobContext(
        job_id="sj_1234567890abcdef",
        work_dir=tmp_path,
        cancel_event=Event(),
        max_artifact_bytes=1200,
    )
    with pytest.raises(
        StudioJobRefused, match="Recording source is unavailable or exceeds its limit"
    ):
        run_recording_job(context, task.model_dump(mode="json"))
    assert context.artifacts == ()


def test_embedded_recording_admission_checks_authority_limit(client: TestClient) -> None:
    """Reject a job that supplies a byte ceiling different from its authority."""
    upload, declaration = _upload(client, b"npy", "npy")
    request = RecordingRequest.model_validate(
        {"action": "inspect", "upload_id": upload, "source": declaration}
    )
    app = client.app
    assert isinstance(app, FastAPI)
    manager = app.state.studio_job_manager
    task = RecordingTask(
        request=request, max_bytes=client.get("/api/recordings/catalogue").json()["max_bytes"] - 1
    )
    with pytest.raises(
        StudioJobRefused, match="Recording admission does not match the storage configuration"
    ):
        manager.submit_process_task(
            kind="analysis",
            owner="alice",
            request_id=None,
            task_path=RECORDING_TASK_PATH,
            payload=task.model_dump(mode="json"),
        )
    assert manager.list_records(actor="alice") == ()


def test_recording_replays_the_same_admitted_operation(client: TestClient) -> None:
    """Return the same admitted job for an exact retry of a sealed input."""
    buffer = io.BytesIO()
    np.save(buffer, np.zeros((17, 3), dtype=np.int8))
    upload, source = _upload(client, buffer.getvalue(), "npy")
    body = {"action": "inspect", "upload_id": upload, "source": source}
    headers = {"Idempotency-Key": "repeat-recording-request"}
    first = client.post(_JOBS, json=body, headers=headers)
    assert first.status_code == 202, first.text
    repeat = client.post(_JOBS, json=body, headers=headers)
    assert repeat.status_code == 202, repeat.text
    assert repeat.json()["job_id"] == first.json()["job_id"]


def test_recording_cancel_reaps_active_worker_and_withholds_artifact(client: TestClient) -> None:
    """Require an authenticated cancellation through the real process supervisor."""
    buffer = io.BytesIO()
    raster = np.random.default_rng(724).integers(0, 2, size=(20_000, 128), dtype=np.int8)
    np.save(buffer, raster)
    upload_id, source = _upload(client, buffer.getvalue(), "npy")
    result = client.post(
        _JOBS,
        json={
            "action": "encode",
            "upload_id": upload_id,
            "source": source,
            "codec": "predictive",
            "variant": "context",
            "backend": "auto",
            "frame_rows": 512,
        },
    )
    assert result.status_code == 202, result.text
    job = result.json()
    url = f"{_JOBS}/{job['job_id']}"
    stop = time.monotonic() + 20
    while job["status"] == "pending" and time.monotonic() < stop:
        time.sleep(0.03)
        job = client.get(url).json()
    assert job["status"] == "running", job
    assert client.post(url + "/cancel", headers={"x-studio-principal": "bob"}).status_code == 404
    cancelled = client.post(url + "/cancel")
    assert cancelled.status_code == 200, cancelled.text
    job = cancelled.json()
    while job["status"] in {"pending", "running", "cancelling"} and time.monotonic() < stop:
        time.sleep(0.05)
        job = client.get(url).json()
    assert job["status"] == "cancelled", job
    assert job["artifacts"] == []
    assert client.get(url + "/artifact").status_code == 409
