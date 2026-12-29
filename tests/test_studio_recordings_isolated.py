# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Isolated recording storage acceptance

"""Drive verified recording input and output through the real storage peers."""

from __future__ import annotations

import hashlib
import io
import math
import stat
import time
from collections.abc import Iterator
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from sc_neurocore.studio.api.recordings import build_recordings_router
from sc_neurocore.studio.api.runtime import build_studio_api_context
from sc_neurocore.studio.api.security import install_studio_security_middleware
from sc_neurocore.studio.platform.jobs_ledger import StudioJobLedger
from sc_neurocore.studio.platform.jobs_models import StudioJobRefused
from sc_neurocore.studio.platform.policy_models import Principal
from sc_neurocore.studio.platform.recording_limits import RecordingLimits
from sc_neurocore.studio.platform.recording_upload_state import RecordingConflict
from sc_neurocore.studio.platform.recording_uploads import RecordingUploads
from sc_neurocore.studio.platform.settings import StudioRuntimeSettings
from sc_neurocore.studio.platform.storage_artifact_client import artifact_request, exchange_artifact
from sc_neurocore.studio.platform.storage_isolated_jobs import IsolatedJobManager
from sc_neurocore.studio.platform.storage_configuration import StorageBoundaryConfiguration
from sc_neurocore.studio.platform.storage_finish_protocol import (
    FinishArtifact,
    StorageFinishRequest,
    encode_finish_message,
)
from sc_neurocore.studio.platform.storage_isolated_submit import submit_named
from sc_neurocore.studio.platform.storage_peer import read_verified_frame, write_verified_frame
from sc_neurocore.studio.platform.storage_record_protocol import StorageRequester
from sc_neurocore.studio.platform.storage_recording_seed import (
    SeedTransferRequest,
    pull_recording_seed,
    recording_seed_is_pending,
)
from sc_neurocore.studio.platform.storage_requester import delegated
from sc_neurocore.studio.recording_request import (
    RECORDING_ARTIFACT_ROUTE,
    RECORDING_CODEC_ARTIFACT,
    RECORDING_TASK_PATH,
    RecordingRequest,
    RecordingTask,
)
from tests.test_studio_graph_jobs_isolated import (
    base as base,
    boundary as boundary,
    graph_manager as graph_manager,
    graph_timeout as graph_timeout,
    graph_worker_probe as graph_worker_probe,
    launcher as launcher,
    ledger as ledger,
)
from tests.studio_storage_generation_runs import api_runtime
from tests.studio_storage_generation_support import FRAME, Authority
from tests.test_studio_recordings import _JOBS, _begin, _completed, _upload
from tools.host_limits import time_limit

#: Long enough to upload a few bytes on a loaded host, short enough to wait for its end.
SHORT_LIFETIME = math.ceil(time_limit(4))


@pytest.fixture
def expected_peer_refusals() -> list[type[BaseException]]:
    """Record deliberately refused storage exchanges for this witness."""
    return []


@pytest.fixture
def staging_limits(request: pytest.FixtureRequest) -> RecordingLimits:
    """Return the isolated authority's upload policy for the runtime cases."""
    limits: RecordingLimits = getattr(request, "param", RecordingLimits())
    return limits


@pytest.fixture
def authority(
    ledger: StudioJobLedger,
    expected_peer_refusals: list[type[BaseException]],
    staging_limits: RecordingLimits,
) -> Iterator[Authority]:
    """Give the real storage peer handlers the same recording custody as the listener."""
    actual = Authority(ledger)
    uploads = RecordingUploads(
        ledger.path.parent,
        staging_limits,
        is_pending_job=partial(recording_seed_is_pending, ledger, actual.services.workspace),
    )
    actual.services = replace(actual.services, recordings=uploads)
    try:
        yield actual
        actual.join(expected=tuple(expected_peer_refusals))
    finally:
        uploads.close()


@pytest.fixture
def isolated_recordings(graph_manager: IsolatedJobManager, tmp_path: Path) -> Iterator[TestClient]:
    """Compose the recording router with the real peer-checked job authority."""
    app = FastAPI()
    settings = StudioRuntimeSettings(
        enforce_route_policies=True,
        job_root_path=str(tmp_path / "unused-embedded"),
        audit_log_path=str(tmp_path / "audit.jsonl"),
        benchmark_databank_path=str(tmp_path / "databank.jsonl"),
    )
    context = build_studio_api_context(app, settings)
    context.studio_job_manager = graph_manager
    app.state.studio_job_manager = graph_manager
    install_studio_security_middleware(app, context)
    app.include_router(build_recordings_router(context))
    with TestClient(
        app,
        base_url="http://127.0.0.1",
        headers={"x-studio-principal": "alice", "sec-fetch-site": "none"},
    ) as client:
        yield client


def test_isolated_recording_seed_and_verified_export_cross_usual_job_limits(
    isolated_recordings: TestClient,
) -> None:
    """Preserve an actual recording above the general job byte ceiling."""
    samples = np.zeros((131_585, 128), dtype=np.int8)
    samples[::257, 12] = 1
    output = io.BytesIO()
    np.save(output, samples)
    source_bytes = output.getvalue()
    assert len(source_bytes) > 16 << 20

    client = isolated_recordings
    upload_id, source = _upload(client, source_bytes, "npy")
    compressed = _completed(
        client,
        {
            "action": "encode",
            "source": source,
            "upload_id": upload_id,
            "codec": "aer",
            "backend": "python",
            "frame_rows": 2048,
        },
    )
    assert compressed["result"]["frames"] == 65
    blob = client.get(f"{_JOBS}/{compressed['job_id']}/artifact")
    assert blob.status_code == 200, blob.text

    codec_id, codec_source = _upload(client, blob.content, "sc-codec")
    restored = _completed(
        client,
        {"action": "export", "source": codec_source, "upload_id": codec_id, "backend": "python"},
    )
    url = f"{_JOBS}/{restored['job_id']}"
    foreign = {"x-studio-principal": "bob"}
    assert client.get(url, headers=foreign).status_code == 404
    assert client.post(url + "/cancel", headers=foreign).status_code == 404
    assert client.get(url + "/artifact", headers=foreign).status_code == 404
    owner_cancel = client.post(url + "/cancel")
    assert owner_cancel.status_code == 200, owner_cancel.text
    assert owner_cancel.json()["status"] == "completed"
    result = client.get(url + "/artifact")
    assert result.status_code == 200, result.text
    assert len(result.content) > 16 << 20
    assert hashlib.sha256(result.content).hexdigest() == result.headers["x-studio-artifact-sha256"]
    with np.load(io.BytesIO(result.content), allow_pickle=False) as exported:
        np.testing.assert_array_equal(exported[exported.files[0]], samples)


def test_storage_refuses_undeclared_or_corrupted_recording_downloads(
    isolated_recordings: TestClient, authority: Authority, ledger: StudioJobLedger
) -> None:
    """Refuse untrusted requests and altered sealed bytes at the authority."""
    buffer = io.BytesIO()
    np.save(buffer, np.zeros((17, 3), dtype=np.int8))
    upload_id, source = _upload(isolated_recordings, buffer.getvalue(), "npy")
    job = _completed(
        isolated_recordings,
        {
            "action": "encode",
            "upload_id": upload_id,
            "source": source,
            "codec": "aer",
            "backend": "python",
        },
    )
    job_id = str(job["job_id"])
    for name, requester, refusal in (
        (RECORDING_CODEC_ARTIFACT, None, PermissionError),
        ("unlisted.sc-codec", StorageRequester(principal_id="alice", roles=()), KeyError),
    ):
        with pytest.raises(refusal):
            exchange_artifact(
                authority.connect(),
                artifact_request(
                    "default", job_id, name, route=RECORDING_ARTIFACT_ROUTE, requester=requester
                ),
                expected_service_uid=authority.services.api_uid,
                max_bytes=FRAME,
                deadline=time.monotonic() + time_limit(10),
            )
    sealed = ledger.path.parent / job_id / RECORDING_CODEC_ARTIFACT
    changed = bytearray(sealed.read_bytes())
    changed[-1] ^= 1
    mode = stat.S_IMODE(sealed.stat().st_mode)
    try:
        sealed.chmod(mode | stat.S_IWUSR)
        sealed.write_bytes(changed)
    finally:
        sealed.chmod(mode)
    unavailable = isolated_recordings.get(f"{_JOBS}/{job_id}/artifact")
    assert unavailable.status_code == 409, unavailable.text
    assert unavailable.headers.get("x-studio-artifact-sha256") is None


def test_recording_read_requires_an_exact_delegated_route(
    graph_manager: IsolatedJobManager,
) -> None:
    """Refuse a download delegated only for the recording status operation."""
    with (
        delegated(
            Principal("alice", frozenset()),
            method="GET",
            route="/api/recordings/jobs/{job_id}",
            request_id="recording-status-only",
        ),
        pytest.raises(PermissionError, match="recording download requires an authorised actor"),
    ):
        graph_manager.read_recording_artifact("sj_0123456789abcdef", "alice")


def test_isolated_recording_refuses_foreign_source_and_oversize_body(
    isolated_recordings: TestClient,
) -> None:
    """Verify refusal through the delegated storage peer and the unchanged HTTP cap."""
    client = isolated_recordings
    upload_id, _ = _begin(client, b"owned", "npy")
    url = f"/api/recordings/uploads/{upload_id}"
    assert (
        client.put(
            url, params={"offset": 0}, content=b"owned", headers={"x-studio-principal": "bob"}
        ).status_code
        == 404
    )
    assert client.put(url, params={"offset": 0}, content=b"x" * ((1 << 20) + 1)).status_code == 413


@pytest.mark.parametrize("staging_limits", [RecordingLimits(max_bytes=1024)], indirect=True)
def test_a_size_limit_other_than_the_storage_has_admits_no_job(
    isolated_recordings: TestClient, expected_peer_refusals: list[type[BaseException]]
) -> None:
    """The authority allows only its own limit and ends the exchange with any other.

    Parameters
    ----------
    isolated_recordings : TestClient
        Routes with the default limit over an authority that keeps 1,024 bytes.
    expected_peer_refusals : list[type[BaseException]]
        Takes the refusal that the authority raises.
    """
    expected_peer_refusals.append(PermissionError)
    buffer = io.BytesIO()
    np.save(buffer, np.zeros((17, 3), dtype=np.int8))
    upload_id, source = _upload(isolated_recordings, buffer.getvalue(), "npy")
    refused = isolated_recordings.post(
        _JOBS, json={"action": "inspect", "upload_id": upload_id, "source": source}
    )
    assert (refused.status_code, refused.json()) == (
        503,
        {"detail": "Recording storage is unavailable."},
    )


@pytest.fixture
def admitted_recording(
    isolated_recordings: TestClient,
    authority: Authority,
    boundary: StorageBoundaryConfiguration,
) -> tuple[str, RecordingTask]:
    """Make a real storage admission while holding the launcher for the custody witness."""
    upload_id, source = _upload(isolated_recordings, b"sealed recording bytes", "npy")
    spec = RecordingRequest.model_validate(
        {"upload_id": upload_id, "source": source, "action": "inspect"}
    )
    task = RecordingTask(request=spec, max_bytes=RecordingLimits().max_bytes)
    actor = Principal("alice", frozenset())
    with delegated(
        actor, method="POST", route="/api/recordings/jobs", request_id="recording-seed-witness"
    ) as delegation:
        job = submit_named(
            boundary,
            delegation,
            kind="analysis",
            owner=actor.principal_id,
            request_id="recording-seed-witness",
            task_path=RECORDING_TASK_PATH,
            payload=task.model_dump(mode="json"),
            timeout_seconds=time_limit(300),
            seed_inputs={},
            workspace=None,
            idempotency_key="recording-seed-witness",
            experiment_sha256=None,
            admission={"recording_action": "inspect", "recording_max_bytes": task.max_bytes},
            training_config=None,
            connect=authority.connect,
        )
    return job.job_id, task


def _await_upload_expiry(client: TestClient, upload_id: str) -> None:
    """Observe the real upload route until it refuses the expired capability."""
    url = f"/api/recordings/uploads/{upload_id}/seal"
    deadline = time.monotonic() + SHORT_LIFETIME + time_limit(8)
    while time.monotonic() < deadline:
        response = client.post(url)
        if response.status_code == 404:
            return
        assert response.status_code == 200, response.text
        time.sleep(0.05)
    pytest.fail("The upload capability did not expire")


@pytest.mark.parametrize(
    "staging_limits", [RecordingLimits(actor_uploads=1, ttl_seconds=SHORT_LIFETIME)], indirect=True
)
def test_pending_recording_seed_survives_upload_expiry(
    isolated_recordings: TestClient,
    admitted_recording: tuple[str, RecordingTask],
    base: Path,
    authority: Authority,
) -> None:
    """Pull the exact queued bytes through storage after the browser capability expires."""
    job_id, task = admitted_recording
    _await_upload_expiry(isolated_recordings, task.request.upload_id)
    seed = pull_recording_seed(
        api_runtime(base, authority),
        job_id,
        StorageRequester(principal_id="alice", roles=()),
        task,
    )
    with seed.stream as stream:
        assert stream.read() == b"sealed recording bytes"
    source = task.request.source.model_dump(mode="json")
    reply = isolated_recordings.post("/api/recordings/uploads", json=source)
    assert reply.status_code == 201, reply.text


@pytest.mark.parametrize(
    "staging_limits", [RecordingLimits(actor_uploads=1, ttl_seconds=SHORT_LIFETIME)], indirect=True
)
def test_cancelled_recording_releases_expired_seed_quota(
    isolated_recordings: TestClient, admitted_recording: tuple[str, RecordingTask]
) -> None:
    """Reserve quota for a pending seed and reclaim it after real cancellation."""
    job_id, task = admitted_recording
    _await_upload_expiry(isolated_recordings, task.request.upload_id)
    source = task.request.source.model_dump(mode="json")
    blocked = isolated_recordings.post("/api/recordings/uploads", json=source)
    assert blocked.status_code == 413, blocked.text

    cancelled = isolated_recordings.post(f"{_JOBS}/{job_id}/cancel")
    assert cancelled.status_code == 200, cancelled.text
    assert cancelled.json()["status"] == "cancelling"
    replacement = isolated_recordings.post("/api/recordings/uploads", json=source)
    assert replacement.status_code == 201, replacement.text


def test_recording_admission_refuses_a_different_operation(
    graph_manager: IsolatedJobManager, admitted_recording: tuple[str, RecordingTask]
) -> None:
    """Require the named worker's request and durable admission to agree."""
    _, task = admitted_recording
    with (
        delegated(
            Principal("alice", frozenset()),
            method="POST",
            route="/api/recordings/jobs",
            request_id="recording-admission-mismatch",
        ),
        pytest.raises(
            StudioJobRefused, match="recording action and size must match storage admission"
        ),
    ):
        graph_manager.submit_process_task(
            kind="analysis",
            owner="alice",
            request_id="recording-admission-mismatch",
            task_path=RECORDING_TASK_PATH,
            payload=task.model_dump(mode="json"),
            admission={"recording_action": "export", "recording_max_bytes": task.max_bytes},
        )


@pytest.mark.parametrize(
    ("mismatch", "refusal"),
    [
        ("actor", PermissionError),
        ("job", KeyError),
        ("length", RecordingConflict),
        ("sha256", RecordingConflict),
    ],
)
def test_pinned_seed_refuses_mismatch_before_confined_worker_staging(
    admitted_recording: tuple[str, RecordingTask],
    mismatch: str,
    refusal: type[BaseException],
    base: Path,
    authority: Authority,
    expected_peer_refusals: list[type[BaseException]],
) -> None:
    """Witness the production transfer refusing each incorrect custody field."""
    job_id, task = admitted_recording
    actual_source = task.request.source
    declared = actual_source.model_copy(
        update={
            "size": actual_source.size + int(mismatch == "length"),
            "sha256": "0" * 64 if mismatch == "sha256" else actual_source.sha256,
        }
    )
    request = SeedTransferRequest(
        request_id="c" * 32,
        job_id="sj_0123456789abcdef" if mismatch == "job" else job_id,
        workspace="default",
        requester=StorageRequester(
            principal_id="bob" if mismatch == "actor" else "alice", roles=()
        ),
        source=declared,
    )
    expected_peer_refusals.append(refusal)
    deadline = time.monotonic() + time_limit(10)
    uid = authority.services.api_uid
    with authority.connect() as channel:
        write_verified_frame(
            channel,
            request.model_dump_json().encode(),
            expected_uid=uid,
            max_bytes=FRAME,
            deadline=deadline,
        )
        with pytest.raises(EOFError):
            read_verified_frame(channel, expected_uid=uid, max_bytes=FRAME, deadline=deadline)
    assert not list((base / "spool").rglob(".studio_seed"))


def test_a_seed_reply_to_another_request_is_refused(
    admitted_recording: tuple[str, RecordingTask], base: Path, authority: Authority
) -> None:
    """A generation takes no bytes that follow the confirmation of another request."""
    job_id, task = admitted_recording
    authority.alter["recording_seed"] = lambda reply: b"0" * len(reply)
    with pytest.raises(ValueError, match="does not match the generation request"):
        pull_recording_seed(
            api_runtime(base, authority),
            job_id,
            StorageRequester(principal_id="alice", roles=()),
            task,
        )


def test_isolated_recording_finish_refuses_its_dedicated_over_limit_declaration(
    admitted_recording: tuple[str, RecordingTask],
    authority: Authority,
    expected_peer_refusals: list[type[BaseException]],
) -> None:
    """A production finish exchange refuses above the separate recording ceiling."""
    job_id, task = admitted_recording
    envelope = StorageFinishRequest(
        schema_version="studio.storage.finish.v3",
        operation="finish",
        request_id="d" * 32,
        workspace="default",
        job_id=job_id,
        outcome="completed",
        result={},
        error=None,
        artifacts=(
            FinishArtifact(
                relative_path="recording.sc-codec",
                size_bytes=task.max_bytes + 1,
                sha256="0" * 64,
            ),
        ),
        worker_reaped=True,
    )
    expected_peer_refusals.append(ValueError)
    uid = authority.services.api_uid
    deadline = time.monotonic() + time_limit(10)
    with authority.connect() as channel:
        write_verified_frame(
            channel,
            encode_finish_message(envelope),
            expected_uid=uid,
            max_bytes=FRAME,
            deadline=deadline,
        )
        with pytest.raises(EOFError):
            read_verified_frame(channel, expected_uid=uid, max_bytes=FRAME, deadline=deadline)
    assert authority.ledger.record(job_id).status == "pending"
    assert authority.ledger.record(job_id).artifacts == ()
