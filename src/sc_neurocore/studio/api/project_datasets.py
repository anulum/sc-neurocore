# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Signed project dataset routes

"""Expose the owned project attachments and their verified native recording bytes."""

from hashlib import sha256
from typing import Annotated

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field
from starlette.background import BackgroundTask
from starlette.responses import StreamingResponse

from sc_neurocore.studio.api.design import _project_access
from sc_neurocore.studio.api.recordings import _recording_errors
from sc_neurocore.studio.api.runtime import StudioApiContext
from sc_neurocore.studio.platform.jobs_models import StudioJobArtifactUnavailable
from sc_neurocore.studio.project_dataset_approval import (
    DatasetApprovalUnavailable,
    attach_recording_dataset,
)
from sc_neurocore.studio.project_dataset_export import dataset_export_available
from sc_neurocore.studio.project_dataset_export_request import (
    DATASET_EXPORT_ROUTE,
    DATASET_EXPORT_TASK_PATH,
    DatasetExportRequest,
    DatasetExportTask,
)
from sc_neurocore.studio.project_dataset_record import DatasetId, ProjectDataset, Revision
from sc_neurocore.studio.workspace_datasets import (
    DatasetExportLimitExceeded,
    DatasetStorageConflict,
    download_project_dataset,
    list_project_datasets,
    select_project_dataset_export,
)
from sc_neurocore.studio.workspace_store import (
    WorkspaceConflict,
    WorkspaceRecoveryNeeded,
    WorkspaceReplaced,
)

_DATASETS = "/api/project/{name}/datasets"


class AttachDatasetRequest(BaseModel):
    """Choose only the already admitted job, and the project and revision it attaches to."""

    model_config = ConfigDict(extra="forbid", strict=True)

    job_id: Annotated[str, Field(pattern=r"^sj_[0-9a-f]{16}$")]
    expected_revision: Revision
    project_id: str | None = None


_DATASET_ERRORS = (
    KeyError,
    PermissionError,
    WorkspaceConflict,
    DatasetStorageConflict,
    StudioJobArtifactUnavailable,
    DatasetExportLimitExceeded,
    DatasetApprovalUnavailable,
    OSError,
    ValueError,
)


def _dataset_error(error: Exception) -> HTTPException:
    """Convert a dataset storage or policy failure to a public response."""
    if isinstance(error, (KeyError, PermissionError)):
        return HTTPException(404, "Project, recording or dataset not found.")
    if isinstance(error, WorkspaceConflict):
        return HTTPException(409, f"The project is now at revision {error.actual}.")
    if isinstance(error, (WorkspaceRecoveryNeeded, WorkspaceReplaced)):
        return HTTPException(409, error.to_public_detail())
    if isinstance(error, (DatasetStorageConflict, StudioJobArtifactUnavailable)):
        return HTTPException(409, "The selected recording or dataset conflicts with this request.")
    if isinstance(error, DatasetExportLimitExceeded):
        return HTTPException(413, "The selected recording exceeds the export byte allowance.")
    if isinstance(error, DatasetApprovalUnavailable):
        return HTTPException(503, "The signed dataset verifier is unavailable.")
    if isinstance(error, OSError):
        return HTTPException(503, "Project dataset storage is unavailable.")
    return HTTPException(422, "The signed dataset could not be verified for this recording.")


def build_project_dataset_router(context: StudioApiContext) -> APIRouter:
    """Route signed project attachments through the actor-owned Studio job service."""
    router = APIRouter()

    @router.post(_DATASETS)
    def attach(name: str, target: AttachDatasetRequest, request: Request) -> ProjectDataset:
        """Verify and persist an owned event recording in an existing revision.

        ``project_id`` is the project that the caller opened. Nothing is attached, with
        HTTP 409, when the name belongs to another project by now.
        """
        actor, is_admin = _project_access(request)
        try:
            return attach_recording_dataset(
                name,
                target.expected_revision,
                actor=actor,
                is_admin=is_admin,
                job=context.studio_job_manager.record(target.job_id),
                project_id=target.project_id,
            )
        except _DATASET_ERRORS as error:
            raise _dataset_error(error) from error

    @router.get("/api/projects/{name}/datasets")
    @router.get(_DATASETS)
    def list_datasets(
        name: str, request: Request, project_id: str | None = None
    ) -> tuple[ProjectDataset, ...]:
        """List durable dataset attachments for the authenticated actor.

        The records do not name their project. State ``project_id`` to be refused with
        HTTP 409 when the name belongs to another project by now.
        """
        actor, is_admin = _project_access(request)
        try:
            return list_project_datasets(name, actor, is_admin=is_admin, project_id=project_id)
        except _DATASET_ERRORS as error:
            raise _dataset_error(error) from error

    @router.get(_DATASETS + "/{dataset_id}/recording")
    def recording(name: str, dataset_id: DatasetId, request: Request) -> StreamingResponse:
        """Stream the verified target Spike Log for an actor-owned dataset."""
        actor, is_admin = _project_access(request)
        try:
            data = download_project_dataset(
                name,
                actor,
                dataset_id,
                context.settings.recording_limits.max_bytes,
                is_admin=is_admin,
            )
        except _DATASET_ERRORS as error:
            raise _dataset_error(error) from error
        return StreamingResponse(
            data.chunks(),
            media_type="application/octet-stream",
            background=BackgroundTask(data.stream.close),
            headers={
                "Content-Disposition": 'attachment; filename="recording.slog"',
                "Content-Length": str(data.artifact.size_bytes),
                "X-Studio-Artifact-SHA256": data.artifact.sha256,
            },
        )

    @router.post(DATASET_EXPORT_ROUTE, status_code=202)
    def export_dataset(
        name: str, dataset_id: DatasetId, choice: DatasetExportRequest, request: Request
    ) -> dict[str, object]:
        """Submit a verified DVS export of the actor's exact approved recording."""
        actor, is_admin = _project_access(request)
        if not dataset_export_available():
            raise HTTPException(503, "Verified DVS dataset export is unavailable.")
        limit = context.settings.recording_limits.max_bytes
        try:
            dataset = select_project_dataset_export(
                name, actor, dataset_id, choice.expected_revision, limit, is_admin=is_admin
            )
            if dataset.source_kind == "nwb":
                raise HTTPException(422, "The selected dataset has no DVS export.")
            task = DatasetExportTask(
                actor=actor,
                project=dataset.project,
                dataset_id=dataset.dataset_id,
                revision=dataset.revision,
                revision_digest=dataset.revision_digest,
                approval=dataset.artifact,
                max_bytes=limit,
                format=choice.format,
            )
        except _DATASET_ERRORS as error:
            raise _dataset_error(error) from error
        digest = sha256(task.model_dump_json().encode()).hexdigest()
        with _recording_errors():
            record = context.studio_job_manager.submit_process_task(
                kind="analysis",
                owner=actor,
                request_id=getattr(request.state, "studio_request_id", None),
                task_path=DATASET_EXPORT_TASK_PATH,
                payload=task.model_dump(mode="json"),
                experiment_sha256=digest,
                admission=task.admission(),
            )
        return record.to_public_dict()

    return router
