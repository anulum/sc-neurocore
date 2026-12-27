# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio recording routes

"""Stage recordings and operate on them through the supervised job service."""

from __future__ import annotations

import asyncio
import hashlib
import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict

from fastapi import APIRouter, Header, HTTPException, Query, Request
from starlette.background import BackgroundTask
from starlette.responses import Response, StreamingResponse

from sc_neurocore.spike_codec import list_codec_descriptors, probe_codec
from sc_neurocore.studio.api.runtime import StudioApiContext
from sc_neurocore.studio.event_recording import (
    EVENT_RECORDING_UNAVAILABLE,
    event_recording_available,
)
from sc_neurocore.studio.platform.jobs_admission import StudioJobQueueFull
from sc_neurocore.studio.platform.jobs_models import (
    STUDIO_JOB_ID_PATTERN,
    StudioJobArtifactUnavailable,
    StudioJobConflict,
    StudioJobRecord,
    StudioJobRejected,
)
from sc_neurocore.studio.platform.jobs_worker_refusals import SPIKE_LOG_UNAVAILABLE
from sc_neurocore.studio.platform.policy_models import Principal
from sc_neurocore.studio.platform.recording_limits import RECORDING_CHUNK_BYTES, RecordingKind
from sc_neurocore.studio.platform.recording_upload_state import RecordingConflict, RecordingQuota
from sc_neurocore.studio.platform.storage_recording_protocol import (
    OPEN_UPLOAD_ROUTE,
    SEAL_UPLOAD_ROUTE,
    UPLOAD_ROUTE,
)
from sc_neurocore.studio.project_dataset_approval import approved_datasets_available
from sc_neurocore.studio.project_dataset_export import dataset_export_available
from sc_neurocore.studio.recording_request import (
    RECORDING_ARTIFACT_ROUTE,
    RECORDING_SUBMIT_ROUTE,
    RECORDING_TASK_PATH,
    RecordingRequest,
    RecordingTask,
    SourceDeclaration,
    is_event_recording_kind,
)
from sc_neurocore.studio.spike_log_recording import spike_log_available

_UPLOAD_ID = re.compile(r"[0-9a-f]{48}")


def _actor(request: Request) -> str:
    """Return the gateway-authenticated identity or the local desktop actor."""
    principal = getattr(request.state, "studio_principal", None)
    return principal.principal_id if isinstance(principal, Principal) else "local"


def _require_upload_id(upload_id: str) -> None:
    """Do not forward unrecognised capabilities to either storage service."""
    if not _UPLOAD_ID.fullmatch(upload_id):
        raise HTTPException(404, "Recording upload not found.")


def _require_available(kind: RecordingKind) -> None:
    """Refuse optional formats absent from the installed Studio runtime."""
    if kind == "slog" and not spike_log_available():
        raise HTTPException(503, SPIKE_LOG_UNAVAILABLE)
    if is_event_recording_kind(kind) and not event_recording_available(kind):
        raise HTTPException(503, EVENT_RECORDING_UNAVAILABLE[kind])


@contextmanager
def _recording_errors() -> Iterator[None]:
    """Preserve conflict and quota semantics without leaking service paths."""
    try:
        yield
    except (KeyError, PermissionError) as exc:
        raise HTTPException(404, "Recording or upload not found.") from exc
    except (RecordingConflict, StudioJobConflict, StudioJobArtifactUnavailable) as exc:
        raise HTTPException(409, str(exc)) from exc
    except RecordingQuota as exc:
        raise HTTPException(413, str(exc)) from exc
    except StudioJobQueueFull as exc:
        raise HTTPException(503, detail=exc.to_public_detail()) from exc
    except (StudioJobRejected, ValueError) as exc:
        raise HTTPException(422, "Recording request was refused.") from exc
    except (OSError, EOFError) as exc:
        raise HTTPException(503, "Recording storage is unavailable.") from exc


def _catalogue() -> list[dict[str, object]]:
    """Use the installed codec descriptors and the actual backend probe."""
    codecs: list[dict[str, object]] = []
    for descriptor in list_codec_descriptors():
        variants: list[dict[str, object]] = []
        for variant in descriptor.variants:
            probe = probe_codec(descriptor.name, variant.name)
            backends = probe.backend_choices
            if not descriptor.backend_parameter and probe.python_available:
                backends = ("auto",)
            if backends:
                variants.append({**asdict(variant), "backends": backends})
        if variants:
            codecs.append(
                {"name": descriptor.name, "input_kind": descriptor.input_kind, "variants": variants}
            )
    return codecs


def build_recordings_router(context: StudioApiContext) -> APIRouter:
    """Build standalone recording routes over the configured job and storage authority."""
    router = APIRouter()
    jobs = context.studio_job_manager
    uploads = jobs.recording_staging
    max_bytes = context.settings.recording_limits.max_bytes
    chunk_bytes = min(RECORDING_CHUNK_BYTES, context.settings.max_request_body_bytes)

    def owned_job(job_id: str, request: Request) -> StudioJobRecord:
        """Require actor ownership and an exact recording job."""
        if not STUDIO_JOB_ID_PATTERN.fullmatch(job_id):
            raise HTTPException(404, "Recording job not found.")
        with _recording_errors():
            record = jobs.record(job_id)
        if record.owner != _actor(request) or not record.admission.get("recording_action"):
            raise HTTPException(404, "Recording job not found.")
        return record

    @router.get("/api/recordings/catalogue")
    def recording_catalogue() -> dict[str, object]:
        """Return installed routes and active upload bounds."""
        return {
            "codecs": _catalogue(),
            "max_bytes": max_bytes,
            "chunk_bytes": chunk_bytes,
            "spike_log_available": spike_log_available(),
            "nwb_available": event_recording_available("nwb"),
            "aedat2_available": event_recording_available("aedat2"),
            "aedat31_available": event_recording_available("aedat31"),
            "tabular_dvs_available": event_recording_available("tabular_dvs"),
            "aedat4_available": event_recording_available("aedat4"),
            "nmnist_available": event_recording_available("nmnist"),
            "prophesee_raw_available": event_recording_available("prophesee_raw"),
            "prophesee_hdf5_available": event_recording_available("prophesee_hdf5"),
            "dataset_attachment_available": approved_datasets_available(),
            "dataset_export_available": dataset_export_available(),
        }

    @router.post(OPEN_UPLOAD_ROUTE, status_code=201)
    def open_upload(source: SourceDeclaration, request: Request) -> dict[str, object]:
        """Reserve an upload for the operator's declared bytes and digest."""
        _require_available(source.kind)
        with _recording_errors():
            return asdict(uploads.open(_actor(request), source.recording()))

    @router.put(UPLOAD_ROUTE)
    async def append_upload(
        upload_id: str, request: Request, offset: int = Query(ge=0)
    ) -> dict[str, object]:
        """Commit one bounded body or acknowledge an exact retry."""
        _require_upload_id(upload_id)
        chunk = await request.body()
        if not 0 < len(chunk) <= chunk_bytes:
            raise HTTPException(413, "Recording chunk is outside its byte limit.")
        with _recording_errors():
            result = await asyncio.to_thread(
                uploads.append, _actor(request), upload_id, offset, chunk
            )
        return asdict(result)

    @router.post(SEAL_UPLOAD_ROUTE)
    def seal_upload(upload_id: str, request: Request) -> dict[str, object]:
        """Authorise a source only after its full size and digest match."""
        _require_upload_id(upload_id)
        with _recording_errors():
            return asdict(uploads.seal(_actor(request), upload_id))

    @router.delete(UPLOAD_ROUTE, status_code=204, response_class=Response)
    def discard_upload(upload_id: str, request: Request) -> Response:
        """Release staging after cancellation or successful admission."""
        _require_upload_id(upload_id)
        with _recording_errors():
            uploads.discard(_actor(request), upload_id)
        return Response(status_code=204)

    @router.post(RECORDING_SUBMIT_ROUTE, status_code=202)
    def submit_recording_job(
        spec: RecordingRequest,
        request: Request,
        idempotency_key: str | None = Header(
            default=None, min_length=1, max_length=128, pattern=r"^[!-~]+$"
        ),
    ) -> dict[str, object]:
        """Submit a digest-bound source by reference to the actual process supervisor."""
        if spec.source.size > max_bytes:
            raise HTTPException(413, "Recording source exceeds its byte limit.")
        _require_available(spec.source.kind)
        task = RecordingTask(request=spec, max_bytes=max_bytes)
        with _recording_errors():
            # Half of a surrogate pair is text to JSON and to Python, but has no bytes.
            digest = hashlib.sha256(task.model_dump_json().encode("utf-8")).hexdigest()
            record = jobs.submit_process_task(
                kind="analysis",
                owner=_actor(request),
                request_id=getattr(request.state, "studio_request_id", None),
                task_path=RECORDING_TASK_PATH,
                payload=task.model_dump(mode="json"),
                idempotency_key=idempotency_key,
                experiment_sha256=digest,
                admission={
                    "recording_action": spec.action,
                    "recording_max_bytes": max_bytes,
                    "recording_source_sha256": spec.source.sha256,
                },
            )
        if record.experiment_sha256 != digest:
            raise HTTPException(409, "The job replay key belongs to another request.")
        return record.to_public_dict()

    @router.get("/api/recordings/jobs/{job_id}")
    def recording_job_status(job_id: str, request: Request) -> dict[str, object]:
        """Return the owned job's true status and verified result receipt."""
        return owned_job(job_id, request).to_public_dict()

    @router.post("/api/recordings/jobs/{job_id}/cancel")
    def cancel_recording_job(job_id: str, request: Request) -> dict[str, object]:
        """Ask the worker supervisor to cancel this owned recording."""
        owned_job(job_id, request)
        with _recording_errors():
            return jobs.cancel(job_id).to_public_dict()

    @router.get(RECORDING_ARTIFACT_ROUTE)
    def download_recording(job_id: str, request: Request) -> StreamingResponse:
        """Stream the actor's complete artifact after verifying its manifest and bytes."""
        if not STUDIO_JOB_ID_PATTERN.fullmatch(job_id):
            raise HTTPException(404, "Recording job not found.")
        with _recording_errors():
            data = jobs.read_recording_artifact(job_id, _actor(request))
        return StreamingResponse(
            data.chunks(),
            media_type="application/octet-stream",
            background=BackgroundTask(data.stream.close),
            headers={
                "Content-Disposition": f'attachment; filename="{data.artifact.relative_path}"',
                "Content-Length": str(data.artifact.size_bytes),
                "X-Studio-Artifact-SHA256": data.artifact.sha256,
            },
        )

    return router
