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

from sc_neurocore.bci_studio.bci_studio import SpikeCodec
from sc_neurocore.cli.codec.recording import RecordingOptions, encode_recording
from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform.jobs_context import StudioJobContext
from sc_neurocore.studio.platform.jobs_failures import public_job_error
from sc_neurocore.studio.platform.jobs_models import STUDIO_SEED_INPUT_DIR, StudioJobRefused
from sc_neurocore.studio.platform.jobs_worker_refusals import (
    WORKER_FAILURE_SCHEMA,
    worker_job_error,
    worker_refusal_code,
)
from sc_neurocore.studio.platform.recording_limits import MAX_RECORDING_BYTES, RecordingLimits
from sc_neurocore.studio.platform.settings import (
    StudioRuntimeSettings,
    build_default_studio_runtime_settings,
)
from sc_neurocore.studio.project_dataset_export import run_dataset_export
from sc_neurocore.studio.project_dataset_export_request import (
    DATASET_EXPORT_TASK_PATH,
    DatasetExportTask,
)
from sc_neurocore.studio.recording_job import run_recording_job
from sc_neurocore.studio.recording_request import (
    RECORDING_TASK_PATH,
    RecordingRequest,
    RecordingTask,
)
from tests.test_studio_graph_jobs import graph, terminal_record
from tools.host_limits import time_limit

_UPLOADS = "/api/recordings/uploads"
_JOBS = "/api/recordings/jobs"


@pytest.fixture
def client(tmp_path: Path, request: pytest.FixtureRequest) -> Iterator[TestClient]:
    """Run the installed job service against test-owned durable storage."""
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
    deadline = time.monotonic() + time_limit(30)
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


def _refused_operation(client: TestClient, spec: dict[str, object], reason: str) -> None:
    """Read the format or action refusal from the real submission route."""
    response = client.post(_JOBS, json=spec)
    assert response.status_code == 422, response.text
    assert [error["msg"] for error in response.json()["detail"]] == [f"Value error, {reason}"]


@pytest.mark.parametrize(
    ("selection", "reason"),
    [
        pytest.param(
            {"action": "encode"},
            "encode requires a source recording and a codec",
            id="encoder-needs-codec",
        ),
        pytest.param(
            {"action": "verify"},
            "verify and export require a saved codec file",
            id="verify-needs-codec-packet",
        ),
        pytest.param(
            {"action": "export"},
            "verify and export require a saved codec file",
            id="export-needs-codec-packet",
        ),
        pytest.param(
            {"action": "inspect", "backend": "gpu"},
            "GPU selection is only supported for encoding",
            id="inspect-rejects-gpu",
        ),
        pytest.param(
            {"action": "import"},
            "recording import requires a supported event recording",
            id="sample-matrix-is-not-an-event-import",
        ),
    ],
)
def test_recording_rejects_an_incompatible_operation_and_keeps_the_upload(
    client: TestClient, selection: dict[str, str], reason: str
) -> None:
    """Leave a valid staged recording available for a supported follow-up job."""
    samples = np.array([[0, 1], [1, 0]], dtype=np.int8)
    buffer = io.BytesIO()
    np.save(buffer, samples)
    upload_id, source = _upload(client, buffer.getvalue(), "npy")
    staged: dict[str, object] = {"upload_id": upload_id, "source": source}

    _refused_operation(client, {**staged, **selection}, reason)

    inspected = _completed(client, {**staged, "action": "inspect", "backend": "python"})
    assert inspected["result"]["rows"] == samples.shape[0]
    assert inspected["result"]["channels"] == samples.shape[1]
    assert inspected["result"]["source_dtype"] == "int8"


@pytest.mark.parametrize(
    ("kind", "selection", "reason"),
    [
        pytest.param(
            "slog",
            {"action": "encode", "codec": "aer"},
            "Spike Log accepts wire inspection without sample or codec options",
            id="spike-log-is-inspection-only",
        ),
        pytest.param(
            "nwb",
            {"action": "import", "backend": "rust"},
            "Event recordings accept inspection and approved import with the Python backend",
            id="nwb-import-uses-its-configured-reader",
        ),
        pytest.param(
            "nmnist",
            {"action": "inspect", "sample_rate_hz": 1000},
            "Event recordings use the source events and their recorded clock",
            id="event-clock-cannot-be-overridden",
        ),
    ],
)
def test_recording_rejects_options_outside_the_native_format(
    client: TestClient, kind: str, selection: dict[str, str | int], reason: str
) -> None:
    """Enforce format-specific operation constraints before checking upload custody."""
    request: dict[str, object] = {
        "upload_id": "0" * 48,
        "source": {"kind": kind, "size": 1, "sha256": "0" * 64},
        **selection,
    }
    _refused_operation(client, request, reason)


@pytest.mark.parametrize(
    ("kind", "missing_option"),
    [
        pytest.param("csv", "channels", id="event-csv-needs-channel-count"),
        pytest.param("legacy-rle", "rows", id="legacy-raster-needs-row-count"),
    ],
)
def test_recording_geometry_refusal_recovers_the_exact_raster(
    client: TestClient, kind: str, missing_option: str
) -> None:
    """Require explicit geometry and preserve the actual samples after correction."""
    samples = np.array([[0, 1], [1, 0]], dtype=np.uint8)
    content = (
        b"sample,channel\n0,1\n1,0\n" if kind == "csv" else SpikeCodec().encode(samples.reshape(-1))
    )
    upload_id, source = _upload(client, content, kind)
    complete: dict[str, object] = {
        "upload_id": upload_id,
        "source": source,
        "action": "encode",
        "codec": "aer",
        "backend": "python",
        "rows": int(samples.shape[0]),
        "channels": int(samples.shape[1]),
    }
    _refused_operation(
        client,
        {key: value for key, value in complete.items() if key != missing_option},
        "CSV and legacy RLE require rows and channels",
    )

    inspected = _completed(client, {**complete, "action": "inspect", "codec": None})["result"]
    assert inspected["source_kind"] == kind
    assert inspected["source_dtype"] is None
    assert (inspected["rows"], inspected["channels"]) == samples.shape
    result = _completed(client, complete)["result"]
    assert result["verified"] is True
    preview = result["preview"]
    assert len(preview) == 1
    np.testing.assert_array_equal(next(iter(preview.values())), samples)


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
    staged: dict[str, object] = {"upload_id": upload_id, "source": source}
    _refused_operation(
        client,
        {**staged, "action": "encode", "codec": "aer", "backend": "python"},
        "encode requires a source recording and a codec",
    )
    inspected = _completed(client, {**staged, "action": "inspect", "backend": "python"})["result"]
    assert inspected["source_kind"] == "sc-codec"
    assert (inspected["rows"], inspected["channels"], inspected["frame_rows"]) == (2051, 256, 512)
    assert inspected["sample_rate_hz"] == 1000
    verified = _completed(client, {**staged, "action": "verify", "backend": "python"})
    assert verified["result"]["verified"] is True
    assert verified["result"]["frames"] == 5
    assert verified["artifacts"] == []
    assert client.get(f"{_JOBS}/{verified['job_id']}/artifact").status_code == 409
    reopened = _completed(client, {**staged, "action": "export", "backend": "python"})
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
    assert refused["error"] == (
        "The codec file is damaged or was changed: its checksum does not match its content."
    )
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


def test_configured_recording_byte_ceiling_admits_the_exact_size(tmp_path: Path) -> None:
    """Apply the startup ceiling to the live catalogue, upload and seal routes."""
    buffer = io.BytesIO()
    np.save(buffer, np.array([[0, 1], [1, 0]], dtype=np.int8))
    recording = buffer.getvalue()
    settings = build_default_studio_runtime_settings(
        {
            "SC_NEUROCORE_STUDIO_RECORDING_MAX_BYTES": str(len(recording)),
            "SC_NEUROCORE_STUDIO_JOB_ROOT": str(tmp_path / "jobs"),
            "SC_NEUROCORE_STUDIO_AUDIT_LOG_PATH": str(tmp_path / "audit.jsonl"),
            "SC_NEUROCORE_STUDIO_BENCHMARK_DATABANK": str(tmp_path / "benchmarks.jsonl"),
        }
    )
    headers = {"sec-fetch-site": "none", "x-studio-principal": "alice"}
    with TestClient(create_app(settings), base_url="http://127.0.0.1", headers=headers) as session:
        catalogue = session.get("/api/recordings/catalogue")
        assert catalogue.status_code == 200, catalogue.text
        assert catalogue.json()["max_bytes"] == len(recording)
        _, declaration = _upload(session, recording, "npy")
        assert declaration["size"] == len(recording)
        oversized = session.post(_UPLOADS, json={**declaration, "size": len(recording) + 1})
        assert oversized.status_code == 413, oversized.text


@pytest.mark.parametrize(
    "maximum",
    [pytest.param(0, id="zero"), pytest.param(MAX_RECORDING_BYTES + 1, id="above-one-gib")],
)
def test_invalid_recording_byte_ceiling_refuses_studio_startup(maximum: int) -> None:
    """Stop settings construction when the configured byte ceiling is unusable."""
    message = "^recording byte limit must be between one byte and one GiB$"
    with pytest.raises(ValueError, match=message):
        build_default_studio_runtime_settings(
            {"SC_NEUROCORE_STUDIO_RECORDING_MAX_BYTES": str(maximum)}
        )


@pytest.mark.parametrize(
    ("overrides", "diagnostic"),
    [
        pytest.param(
            {"actor_quota_bytes": 1},
            "recording byte limits must be positive and ordered",
            id="actor-quota-below-single-upload",
        ),
        pytest.param(
            {"actor_uploads": 2, "total_uploads": 1},
            "recording upload limits must be positive and ordered",
            id="actor-slots-above-total",
        ),
        pytest.param(
            {"ttl_seconds": 0},
            "recording upload lifetime must be positive",
            id="immediate-upload-expiry",
        ),
    ],
)
def test_invalid_recording_authority_configuration_is_refused(
    overrides: dict[str, int], diagnostic: str
) -> None:
    """Reject configurations that could not admit and retain an ordinary upload."""
    with pytest.raises(ValueError, match=f"^{diagnostic}$"):
        RecordingLimits(**overrides)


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
    reason = "Recording result exceeds its configured size limit."
    assert json.loads(reply.read_text())["error"] == exported["error"] == reason
    assert exported["artifacts"] == []
    assert client.get(f"{_JOBS}/{exported['job_id']}/artifact").status_code == 409


@pytest.mark.parametrize("client", [RecordingLimits(max_bytes=1024)], indirect=True)
def test_worker_refuses_recording_above_decoded_byte_limit(
    client: TestClient, tmp_path: Path
) -> None:
    """Apply the decoded ceiling to a valid packet that fits the upload ceiling."""
    samples = np.zeros((512, 8), dtype=np.uint8)
    samples[0, 1] = samples[-1, -1] = 1
    source_path = tmp_path / "samples.npy"
    packet_path = tmp_path / "recording.sc-codec"
    np.save(source_path, samples)
    encode_recording(
        source_path, packet_path, RecordingOptions(codec="aer", frame_rows=512), backend="python"
    )
    packet = packet_path.read_bytes()
    assert len(packet) <= 1024 < samples.nbytes
    upload_id, source = _upload(client, packet, "sc-codec")

    job = _terminal(
        client, {"action": "export", "source": source, "upload_id": upload_id, "backend": "python"}
    )

    assert job["status"] == "failed", job
    assert job["result"] is None
    assert job["artifacts"] == []
    reply = tmp_path / "jobs" / job["job_id"] / ".studio_process_result.json"
    reason = "The decoded recording would exceed the size limit of this Studio installation."
    assert json.loads(reply.read_text())["error"] == job["error"] == reason
    assert client.get(f"{_JOBS}/{job['job_id']}/artifact").status_code == 409


def test_recording_inspection_refuses_a_numpy_archive_labelled_as_an_array(
    client: TestClient, tmp_path: Path
) -> None:
    """Reject an archive uploaded as a standalone NumPy array."""
    buffer = io.BytesIO()
    np.savez(buffer, samples=np.array([[0, 1]], dtype=np.int8))
    upload_id, source = _upload(client, buffer.getvalue(), "npy")

    job = _terminal(
        client, {"action": "inspect", "source": source, "upload_id": upload_id, "backend": "python"}
    )

    assert job["status"] == "failed", job
    assert job["result"] is None
    assert job["artifacts"] == []
    reply = tmp_path / "jobs" / job["job_id"] / ".studio_process_result.json"
    reason = "The file is damaged or is not a NumPy array."
    assert json.loads(reply.read_text())["error"] == job["error"] == reason


def _public_reason(refusal: StudioJobRefused) -> str | None:
    """Carry a refusal of the worker across the process boundary and read the public side."""
    code = worker_refusal_code(refusal)
    reply: dict[object, object] = {"failure_schema": WORKER_FAILURE_SCHEMA, "refusal_code": code}
    return public_job_error(worker_job_error(reply, diagnostic="private"))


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
    with pytest.raises(StudioJobRefused) as refused:
        run_recording_job(context, task.model_dump(mode="json"))
    assert (
        _public_reason(refused.value)
        == str(refused.value)
        == "Recording source is unavailable or exceeds its limit."
    )
    assert context.artifacts == ()


def test_recording_worker_refuses_a_replaced_seed_and_accepts_the_restored_bytes(
    tmp_path: Path,
) -> None:
    """Bind a worker inspection to the admitted digest even when the size matches."""
    seed_directory = tmp_path / STUDIO_SEED_INPUT_DIR
    seed_directory.mkdir()
    seed = seed_directory / "recording.npy"
    np.save(seed, np.array([[0, 1]], dtype=np.int8))
    original = seed.read_bytes()
    source = RecordingRequest.model_validate(
        {
            "upload_id": "0" * 48,
            "action": "inspect",
            "source": {
                "kind": "npy",
                "size": len(original),
                "sha256": hashlib.sha256(original).hexdigest(),
            },
        }
    )
    task = RecordingTask(request=source, max_bytes=1200).model_dump(mode="json")
    context = StudioJobContext(
        job_id="sj_1234567890abcdef",
        work_dir=tmp_path,
        cancel_event=Event(),
        max_artifact_bytes=1200,
    )
    np.save(seed, np.array([[1, 0]], dtype=np.int8))
    assert seed.stat().st_size == len(original) and seed.read_bytes() != original

    with pytest.raises(StudioJobRefused, match="not the one that was admitted") as refused:
        run_recording_job(context, task)
    assert _public_reason(refused.value) == str(refused.value)
    assert context.artifacts == ()

    seed.write_bytes(original)
    result = run_recording_job(context, task)
    assert (result["rows"], result["channels"], result["source_dtype"]) == (1, 2, "int8")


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


def test_recording_cancel_reaps_active_worker_and_withholds_artifact(
    client: TestClient, tmp_path: Path
) -> None:
    """Stop a real encoder while it writes and leave neither a download nor its scratch."""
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
    folder = tmp_path / "jobs" / job["job_id"]
    stop = time.monotonic() + time_limit(20.0)
    while not list(folder.glob(".studio_scratch/.sc-neurocore-codec-*/output")):
        assert time.monotonic() < stop
        time.sleep(0.001)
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
    assert not (folder / ".studio_scratch").exists()
    assert sorted(path.name for path in folder.iterdir()) == [
        ".studio_process_payload.json",
        ".studio_seed",
    ]


def _export_task(max_bytes: int) -> DatasetExportTask:
    """Build an export task of an approved recording within the job ceiling.

    Parameters
    ----------
    max_bytes : int
        Recording ceiling of the job service.

    Returns
    -------
    DatasetExportTask
        Validated export task for the actor ``alice``.
    """

    def ref(data: bytes, basis: str = "raw_bytes") -> dict[str, str]:
        """Describe exact bytes as a content reference."""
        return {
            "digest": "sha256:" + hashlib.sha256(data).hexdigest(),
            "byte_length": str(len(data)),
            "media_type": "application/octet-stream",
            "digest_basis": basis,
        }

    approval = {
        "source": ref(b"source"),
        "target": ref(b"target"),
        "verdict": "lossless-verified",
        "conversion": ref(b"conversion", "jcs_content"),
        "inventory": ref(b"inventory", "jcs_content"),
        "manifest": ref(b"manifest", "jcs_content"),
        "signature": ref(b"signature"),
        "policy": ref(b"policy", "jcs_content"),
        "evaluation_mode": "current",
        "evaluation_time": "2026-12-11T00:00:00Z",
        "current_eligibility": "eligible",
    }
    return DatasetExportTask.model_validate(
        {
            "actor": "alice",
            "project": "Owned session",
            "dataset_id": "d" * 64,
            "revision": 1,
            "revision_digest": "sha256:" + "e" * 64,
            "approval": approval,
            "max_bytes": max_bytes,
            "format": "npz",
        }
    )


def test_an_export_without_its_signed_source_says_that_it_did_not_succeed(tmp_path: Path) -> None:
    """The worker of an installation without the signed DVS source refuses in public words."""
    context = StudioJobContext(
        job_id="sj_1234567890abcdef",
        work_dir=tmp_path,
        cancel_event=Event(),
        max_artifact_bytes=1200,
    )
    with pytest.raises(StudioJobRefused, match="dataset could not be exported") as refused:
        run_dataset_export(context, _export_task(1200).model_dump(mode="json"))
    assert _public_reason(refused.value) == str(refused.value)
    assert context.artifacts == ()


def test_dataset_export_admission_matches_the_authorized_recording(client: TestClient) -> None:
    """The job service admits an export only for its actor, admission and seedless ceiling."""
    app = client.app
    assert isinstance(app, FastAPI)
    manager = app.state.studio_job_manager
    ceiling = client.get("/api/recordings/catalogue").json()["max_bytes"]
    task = _export_task(ceiling)
    admission = task.admission()
    refusals: list[dict[str, Any]] = [
        {"owner": "mallory", "admission": admission},
        {"owner": "alice", "admission": {**admission, "recording_export_format": "csv"}},
        {"owner": "alice", "admission": admission, "seed_inputs": {"extra.bin": b"x"}},
        {"owner": "alice", "admission": admission, "payload": _export_task(ceiling - 1)},
    ]
    for refused in refusals:
        selected = refused.pop("payload", task)
        with pytest.raises(StudioJobRefused, match="Dataset export admission differs"):
            manager.submit_process_task(
                kind="analysis",
                request_id=None,
                task_path=DATASET_EXPORT_TASK_PATH,
                payload=selected.model_dump(mode="json"),
                **refused,
            )
    assert manager.list_records(actor="alice") == ()
    record = manager.submit_process_task(
        kind="analysis",
        owner="alice",
        request_id=None,
        task_path=DATASET_EXPORT_TASK_PATH,
        payload=task.model_dump(mode="json"),
        admission=admission,
    )
    assert record.owner == "alice"
    final = terminal_record(client, f"/api/recordings/jobs/{record.job_id}")
    assert final["status"] in {"failed", "completed"}
