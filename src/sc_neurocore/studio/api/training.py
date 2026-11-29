# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio training-monitor routes

"""Start, inspect, stop, checkpoint, and stream Studio training jobs."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request

from sc_neurocore.studio._training_control import (
    _export_training_checkpoint,
    _get_training_status,
    _list_jobs,
    _start_training,
    _stop_training,
    _training_job_accessible,
)
from sc_neurocore.studio._training_stream import _stream_metrics
from sc_neurocore.studio.api.common import _safe
from sc_neurocore.studio.api.runtime import StudioApiContext
from sc_neurocore.studio.platform.policy_models import Principal
from sc_neurocore.studio.training_contract import list_target_profiles
from sc_neurocore.studio.training import (
    import_training_checkpoint,
    list_cell_types,
    list_surrogates,
)


def _request_access(request: Request) -> tuple[str, bool, str | None]:
    """Return ``(actor, is_admin, request_id)`` from Studio request state."""
    principal = getattr(request.state, "studio_principal", None)
    raw_request_id = getattr(request.state, "studio_request_id", None)
    request_id = raw_request_id if isinstance(raw_request_id, str) else None
    if isinstance(principal, Principal):
        return principal.principal_id, "studio.admin" in principal.roles, request_id
    return "local", True, request_id


def build_training_router(context: StudioApiContext) -> APIRouter:
    """Build the training monitor router over shared Studio runtime state."""
    router = APIRouter()
    studio_job_manager = context.studio_job_manager

    @router.get("/api/training/surrogates")
    def api_surrogates() -> Any:
        return list_surrogates()

    @router.get("/api/training/cell-types")
    def api_cell_types() -> Any:
        return list_cell_types()

    @router.get("/api/training/target-profiles")
    def api_target_profiles() -> Any:
        return list_target_profiles()

    @router.post("/api/training/start")
    def api_training_start(data: dict[str, Any], request: Request) -> Any:
        actor, _is_admin, request_id = _request_access(request)
        return _safe(
            lambda: _start_training(
                data,
                studio_job_manager,
                owner=actor,
                request_id=request_id,
            )
        )

    @router.post("/api/training/stop")
    def api_training_stop(data: dict[str, Any], request: Request) -> Any:
        job_id = data.get("job_id", "")
        if not job_id:
            raise HTTPException(422, "job_id required")
        actor, is_admin, _request_id = _request_access(request)
        result = _stop_training(job_id, studio_job_manager, actor=actor, is_admin=is_admin)
        if result.get("error") and "job_id" not in result:
            raise HTTPException(404, result["error"])
        return result

    @router.get("/api/training/jobs")
    def api_training_jobs(request: Request) -> Any:
        actor, is_admin, _request_id = _request_access(request)
        return _list_jobs(studio_job_manager, actor=actor, is_admin=is_admin)

    @router.get("/api/training/status/{job_id}")
    def api_training_status(job_id: str, request: Request) -> Any:
        actor, is_admin, _request_id = _request_access(request)
        result = _get_training_status(job_id, studio_job_manager, actor=actor, is_admin=is_admin)
        if result.get("error") and "job_id" not in result:
            raise HTTPException(404, result["error"])
        return result

    @router.get("/api/training/checkpoint/{job_id}")
    def api_training_checkpoint_export(job_id: str, request: Request) -> Any:
        """Export one portable Training Monitor checkpoint."""
        actor, is_admin, _request_id = _request_access(request)
        result = _export_training_checkpoint(
            job_id, studio_job_manager, actor=actor, is_admin=is_admin
        )
        if result.get("error"):
            raise HTTPException(404, result["error"])
        return result

    @router.post("/api/training/checkpoint/import")
    def api_training_checkpoint_import(data: dict[str, Any]) -> Any:
        """Validate an imported Training Monitor checkpoint."""
        return _safe(lambda: import_training_checkpoint(data))

    @router.get("/api/training/stream/{job_id}")
    def api_training_stream(job_id: str, request: Request) -> Any:
        from starlette.responses import StreamingResponse

        actor, is_admin, _request_id = _request_access(request)
        if not is_admin and not _training_job_accessible(
            job_id, studio_job_manager, actor=actor, is_admin=is_admin
        ):
            raise HTTPException(404, "Job not found")
        return StreamingResponse(
            _stream_metrics(job_id, studio_job_manager, actor=actor, is_admin=is_admin),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return router
