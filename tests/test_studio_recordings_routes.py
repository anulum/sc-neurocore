# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — recording upload and job routes over a stand-in job service

"""Serve the recording routes over a stand-in job service and codec catalogue.

The upload staging and the job supervisor have their own tests. Here they are
replaced by small objects so every route outcome and every error mapping of the
handlers can be reached deterministically.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from sc_neurocore.studio.api import recordings
from sc_neurocore.studio.api.runtime import build_studio_api_context
from sc_neurocore.studio.platform.jobs_admission import StudioJobQueueFull
from sc_neurocore.studio.platform.jobs_models import StudioJobConflict, StudioJobRejected
from sc_neurocore.studio.platform.jobs_worker_refusals import SPIKE_LOG_UNAVAILABLE
from sc_neurocore.studio.platform.recording_limits import RecordingLimits
from sc_neurocore.studio.platform.recording_upload_state import RecordingConflict, RecordingQuota
from sc_neurocore.studio.platform.settings import StudioRuntimeSettings

_UPLOAD = "a" * 48
_JOB = "sj_0123456789abcdef"
_SOURCE = {"kind": "sc-codec", "size": 64, "sha256": "b" * 64}


@dataclass(frozen=True)
class _Upload:
    """Path-free upload state returned by the staging service."""

    upload_id: str
    received: int


@dataclass(frozen=True)
class _Variant:
    """Codec variant descriptor."""

    name: str


class _Uploads:
    """Upload staging stand-in that records calls or raises a configured error."""

    def __init__(self) -> None:
        """Start without a configured error."""
        self.error: Exception | None = None
        self.discarded: list[str] = []

    def _result(self, received: int) -> _Upload:
        """Return the upload state or raise the configured error.

        Parameters
        ----------
        received : int
            Bytes received so far.

        Returns
        -------
        _Upload
            Upload state.
        """
        if self.error is not None:
            raise self.error
        return _Upload(_UPLOAD, received)

    def open(self, actor: str, declaration: object) -> _Upload:
        """Reserve an upload."""
        return self._result(0)

    def append(self, actor: str, upload_id: str, offset: int, chunk: bytes) -> _Upload:
        """Commit one chunk."""
        return self._result(offset + len(chunk))

    def seal(self, actor: str, upload_id: str) -> _Upload:
        """Seal the upload."""
        return self._result(64)

    def discard(self, actor: str, upload_id: str) -> None:
        """Discard the upload."""
        self._result(0)
        self.discarded.append(upload_id)


class _Jobs:
    """Job supervisor stand-in for recording jobs."""

    def __init__(self) -> None:
        """Start with one owned completed recording job."""
        self.recording_staging = _Uploads()
        self.owner = "local"
        self.action: object = "verify"
        self.replayed = False

    def _record(self) -> SimpleNamespace:
        """Return the stored job record.

        Returns
        -------
        types.SimpleNamespace
            Record with owner, admission and public form.
        """
        return SimpleNamespace(
            owner=self.owner,
            admission={"recording_action": self.action},
            to_public_dict=lambda: {"job_id": _JOB, "status": "completed"},
        )

    def record(self, job_id: str) -> SimpleNamespace:
        """Read one job."""
        return self._record()

    def cancel(self, job_id: str) -> SimpleNamespace:
        """Cancel one job."""
        return self._record()

    def submit_process_task(self, **kwargs: object) -> SimpleNamespace:
        """Accept the task, or replay another request's job."""
        digest = "0" * 64 if self.replayed else kwargs["experiment_sha256"]
        return SimpleNamespace(
            experiment_sha256=digest, to_public_dict=lambda: {"job_id": _JOB, "status": "pending"}
        )

    def read_recording_artifact(self, job_id: str, actor: str) -> SimpleNamespace:
        """Return a verified artifact snapshot."""
        data = b"codec bytes"
        return SimpleNamespace(
            chunks=lambda: iter([data]),
            stream=SimpleNamespace(close=lambda: None),
            artifact=SimpleNamespace(
                relative_path="recording.sc-codec",
                size_bytes=len(data),
                sha256=sha256(data).hexdigest(),
            ),
        )


@pytest.fixture
def served(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Iterator[tuple[TestClient, _Jobs, dict[str, bool]]]:
    """Serve the recording router over the real API context with a stand-in job service.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Replaces the availability probes and the job service calls the handlers make.
    tmp_path : pathlib.Path
        Private project, job and audit storage of the real context.

    Yields
    ------
    tuple of TestClient, _Jobs and dict
        The client, the job stand-in and the switchable availability flags.
    """
    available = {"slog": True, "event": True}
    monkeypatch.setattr(recordings, "spike_log_available", lambda: available["slog"])
    monkeypatch.setattr(recordings, "event_recording_available", lambda kind: available["event"])
    monkeypatch.setattr(recordings, "approved_datasets_available", lambda: False)
    monkeypatch.setattr(recordings, "dataset_export_available", lambda: False)
    monkeypatch.setenv("SC_NEUROCORE_STUDIO_PROJECT_ROOT", str(tmp_path / "projects"))
    app = FastAPI()
    settings = StudioRuntimeSettings(
        job_root_path=str(tmp_path / "jobs"),
        audit_log_path=str(tmp_path / "audit.jsonl"),
        recording_limits=RecordingLimits(max_bytes=1024),
        max_request_body_bytes=16,
    )
    context = build_studio_api_context(app, settings)
    jobs = _Jobs()
    manager = context.studio_job_manager
    for name in ("record", "cancel", "submit_process_task", "read_recording_artifact"):
        monkeypatch.setattr(manager, name, getattr(jobs, name))
    monkeypatch.setattr(
        type(manager), "recording_staging", property(lambda self: jobs.recording_staging)
    )
    app.include_router(recordings.build_recordings_router(context))
    with TestClient(app) as client:
        yield client, jobs, available


def test_the_catalogue_lists_only_codecs_with_a_usable_backend(
    served: tuple[TestClient, _Jobs, dict[str, bool]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Python-only codec offers ``auto``; codecs and variants without a backend are hidden."""
    client, _, _ = served
    descriptors = [
        SimpleNamespace(
            name="python-only",
            input_kind="binary_raster",
            backend_parameter=False,
            variants=(_Variant("plain"),),
        ),
        SimpleNamespace(
            name="native",
            input_kind="binary_raster",
            backend_parameter=True,
            variants=(_Variant("fast"), _Variant("missing")),
        ),
        SimpleNamespace(
            name="unavailable",
            input_kind="numeric_waveform",
            backend_parameter=True,
            variants=(_Variant("missing"),),
        ),
    ]
    choices = {"plain": (), "fast": ("rust",), "missing": ()}
    monkeypatch.setattr(recordings, "list_codec_descriptors", lambda: descriptors)
    monkeypatch.setattr(
        recordings,
        "probe_codec",
        lambda name, variant: SimpleNamespace(
            backend_choices=choices[variant], python_available=name == "python-only"
        ),
    )
    catalogue = client.get("/api/recordings/catalogue").json()
    assert catalogue["codecs"] == [
        {
            "name": "python-only",
            "input_kind": "binary_raster",
            "variants": [{"name": "plain", "backends": ["auto"]}],
        },
        {
            "name": "native",
            "input_kind": "binary_raster",
            "variants": [{"name": "fast", "backends": ["rust"]}],
        },
    ]
    assert (catalogue["max_bytes"], catalogue["chunk_bytes"]) == (1024, 16)


def test_uploads_open_append_seal_and_discard(
    served: tuple[TestClient, _Jobs, dict[str, bool]],
) -> None:
    """The staging service's state is returned for each upload step."""
    client, jobs, _ = served
    route = f"/api/recordings/uploads/{_UPLOAD}"
    opened = client.post("/api/recordings/uploads", json=_SOURCE)
    assert (opened.status_code, opened.json()) == (201, {"upload_id": _UPLOAD, "received": 0})
    appended = client.put(route, params={"offset": 4}, content=b"0123")
    assert appended.json() == {"upload_id": _UPLOAD, "received": 8}
    assert client.post(f"{route}/seal").json()["received"] == 64
    discarded = client.delete(route)
    assert discarded.status_code == 204 and jobs.recording_staging.discarded == [_UPLOAD]


def test_unrecognised_upload_capabilities_and_chunks_are_refused(
    served: tuple[TestClient, _Jobs, dict[str, bool]],
) -> None:
    """An invalid upload identity is not found and a chunk must fit its byte limit."""
    client, _, _ = served
    bad = "/api/recordings/uploads/not-an-upload"
    assert client.put(bad, params={"offset": 0}, content=b"x").status_code == 404
    assert client.post(f"{bad}/seal").status_code == 404
    assert client.delete(bad).status_code == 404
    route = f"/api/recordings/uploads/{_UPLOAD}"
    assert client.put(route, params={"offset": 0}, content=b"").status_code == 413
    assert client.put(route, params={"offset": 0}, content=b"x" * 17).status_code == 413


@pytest.mark.parametrize(("kind", "message"), [("slog", SPIKE_LOG_UNAVAILABLE), ("aedat2", None)])
def test_uninstalled_formats_are_unavailable(
    served: tuple[TestClient, _Jobs, dict[str, bool]], kind: str, message: str | None
) -> None:
    """Spike Log and event formats are refused when their libraries are absent."""
    client, _, available = served
    available["slog"] = available["event"] = False
    opened = client.post("/api/recordings/uploads", json={**_SOURCE, "kind": kind})
    assert opened.status_code == 503
    if message is not None:
        assert opened.json() == {"detail": message}


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (KeyError("x"), 404),
        (RecordingConflict("busy"), 409),
        (StudioJobConflict("replayed"), 409),
        (RecordingQuota("full"), 413),
        (StudioJobQueueFull(running=1, queued=2, limit=2), 503),
        (StudioJobRejected("policy"), 422),
        (ValueError("bad"), 422),
        (OSError("disk"), 503),
        (EOFError("short"), 503),
    ],
    ids=["missing", "conflict", "job-conflict", "quota", "queue", "rejected", "value", "os", "eof"],
)
def test_staging_failures_have_public_statuses(
    served: tuple[TestClient, _Jobs, dict[str, bool]], error: Exception, status: int
) -> None:
    """Each staging failure maps to one public status without service details."""
    client, jobs, _ = served
    jobs.recording_staging.error = error
    opened = client.post("/api/recordings/uploads", json=_SOURCE)
    assert opened.status_code == status
    if isinstance(error, StudioJobQueueFull):
        assert opened.json()["detail"]["error"] == "job_queue_full"


def _job_request() -> dict[str, object]:
    """Build a verification request for a saved codec file.

    Returns
    -------
    dict of str to object
        Recording request payload.
    """
    return {"upload_id": _UPLOAD, "source": _SOURCE, "action": "verify"}


def test_jobs_are_submitted_read_cancelled_and_downloaded(
    served: tuple[TestClient, _Jobs, dict[str, bool]],
) -> None:
    """An owned recording job is visible through every job route."""
    client, _, _ = served
    submitted = client.post("/api/recordings/jobs", json=_job_request())
    assert (submitted.status_code, submitted.json()["status"]) == (202, "pending")
    assert client.get(f"/api/recordings/jobs/{_JOB}").json()["status"] == "completed"
    assert client.post(f"/api/recordings/jobs/{_JOB}/cancel").status_code == 200
    download = client.get(f"/api/recordings/jobs/{_JOB}/artifact")
    assert download.content == b"codec bytes"
    assert download.headers["content-disposition"] == 'attachment; filename="recording.sc-codec"'


def test_oversize_and_replayed_job_requests_are_refused(
    served: tuple[TestClient, _Jobs, dict[str, bool]],
) -> None:
    """A source above the limit and a replay key of another request are refused."""
    client, jobs, _ = served
    oversize = {**_job_request(), "source": {**_SOURCE, "size": 1025}}
    assert client.post("/api/recordings/jobs", json=oversize).status_code == 413
    jobs.replayed = True
    assert client.post("/api/recordings/jobs", json=_job_request()).status_code == 409


def test_jobs_of_other_actors_or_kinds_are_not_found(
    served: tuple[TestClient, _Jobs, dict[str, bool]],
) -> None:
    """Malformed identities, foreign owners and non-recording jobs are not found."""
    client, jobs, _ = served
    assert client.get("/api/recordings/jobs/not-a-job").status_code == 404
    assert client.get("/api/recordings/jobs/not-a-job/artifact").status_code == 404
    jobs.owner = "someone-else"
    assert client.get(f"/api/recordings/jobs/{_JOB}").status_code == 404
    jobs.owner, jobs.action = "local", None
    assert client.post(f"/api/recordings/jobs/{_JOB}/cancel").status_code == 404
