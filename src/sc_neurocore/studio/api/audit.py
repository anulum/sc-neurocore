# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio audit and evidence routes

"""Expose audit export, quarantine lifecycle, and evidence-bundle adapters."""

from __future__ import annotations

from typing import Any, cast

from fastapi import APIRouter, HTTPException, Query, Request

from sc_neurocore.studio.api.common import _safe
from sc_neurocore.studio.api.evidence_jobs import (
    EvidenceInputLimitExceeded,
    EvidenceSeedInputs,
    prepare_evidence_process_payload,
)
from sc_neurocore.studio.api.runtime import StudioApiContext
from sc_neurocore.studio.api.schemas import (
    StudioAuditQuarantineArchivePurgeRequest,
    StudioAuditQuarantineArchiveRequest,
    StudioAuditQuarantineArchiveRestoreRequest,
    StudioAuditQuarantineArchiveValidateRequest,
    StudioEvidenceBundleRequest,
)
from sc_neurocore.studio.evidence_refusals import EvidenceRecordRefused
from sc_neurocore.studio.platform import (
    STUDIO_AUDIT_QUARANTINE_RESTORE_OWNER,
    AuditExportValue,
    AuditSinkError,
    JsonlAuditSink,
    StudioJobArtifactUnavailable,
    build_studio_audit_quarantine_archive_retention_plan,
    purge_studio_audit_quarantine_archive_prune_candidates,
    validate_studio_audit_quarantine_archive,
)
from sc_neurocore.studio.platform.jobs_admission import StudioJobQueueFull
from sc_neurocore.studio.project import load_project
from sc_neurocore.studio.project_manifest import build_project_save_manifest


_REQUEST_FIELDS = {
    "project_payload": "project_name",
    "simulation_payloads": "simulation_results",
    "analysis_payloads": "analysis_results",
    "model_scan_payloads": "model_scan_results",
    "weight_restore_payloads": "weight_restore_results",
    "weight_restore_attach_payloads": "weight_restore_attach_results",
    "audit_export": "include_audit",
    "": None,
}


def _refused_record(refusal: EvidenceRecordRefused) -> dict[str, object]:
    """Return the answer for a record that cannot go into a bundle.

    Parameters
    ----------
    refusal : EvidenceRecordRefused
        Reason and place of the record in the arguments of the bundle writer.

    Returns
    -------
    dict[str, object]
        A fixed code, the reason, the field of the request that holds the record and the
        position in this field. The field is None if several records contradict each
        other, and the position is None outside a list.
    """
    return {
        "error": "evidence_record_refused",
        "reason": str(refusal),
        "field": _REQUEST_FIELDS.get(refusal.source, refusal.source),
        "index": refusal.index,
    }


def _bundled_project(export_request: StudioEvidenceBundleRequest) -> dict[str, Any] | None:
    """Load the project that a bundle names and compare it with the receipt of its save.

    Parameters
    ----------
    export_request : StudioEvidenceBundleRequest
        Request that may name a project and carry the receipt of a save.

    Returns
    -------
    dict[str, Any] | None
        The stored project, or ``None`` when the request names none.

    Raises
    ------
    HTTPException
        404 for an absent project, 409 for a receipt of another content.
    """
    project_name = export_request.project_name
    if project_name is None:
        return None
    loaded_project: dict[str, Any] = _safe(
        lambda: load_project(
            project_name,
            revision=export_request.project_revision,
            project_id=export_request.project_id,
        )
    )
    if "error" in loaded_project:
        raise HTTPException(status_code=404, detail=loaded_project["error"])
    replay = export_request.command_replay or {}
    if replay.get("route") == "/api/project/save" and "request_sha256" in replay:
        # A save receipt hashes the original payload, without history metadata.
        payload = {key: loaded_project[key] for key in ("name", "saved_at", "version", "state")}
        receipt = build_project_save_manifest(
            name=project_name,
            saved_at=payload["saved_at"],
            version=payload["version"],
            state=payload["state"],
            project_payload=payload,
        )
        if receipt.project_sha256 != replay["request_sha256"]:
            raise HTTPException(status_code=409, detail="project_receipt_mismatch")
    return loaded_project


def build_audit_router(context: StudioApiContext) -> APIRouter:
    """Build the audit and evidence router over shared Studio runtime state."""
    router = APIRouter()
    settings = context.settings
    studio_audit_sink = context.studio_audit_sink
    studio_job_manager = context.studio_job_manager

    @router.get("/api/studio/audit/status")
    def api_studio_audit_status() -> dict[str, bool | int | str | None]:
        """Return path-free health for the configured Studio audit sink."""
        return studio_audit_sink.status().to_public_dict()

    @router.get("/api/studio/audit/export")
    def api_studio_audit_export(limit: int = 100) -> dict[str, AuditExportValue]:
        """Return a bounded, path-free audit export for Studio administrators."""
        if not isinstance(studio_audit_sink, JsonlAuditSink):
            raise HTTPException(status_code=409, detail="audit_export_unavailable")
        if limit < 1 or limit > 1000:
            raise HTTPException(status_code=422, detail="Audit export limit must be 1..1000")
        try:
            return studio_audit_sink.export_recent(limit=limit).to_public_dict()
        except AuditSinkError as exc:
            raise HTTPException(status_code=503, detail="audit_export_failed") from exc

    @router.get("/api/studio/audit/quarantine/export")
    def api_studio_audit_quarantine_export(
        limit: int = 100,
    ) -> dict[str, AuditExportValue]:
        """Return path-free quarantined audit rows for incident handoff."""
        if not isinstance(studio_audit_sink, JsonlAuditSink):
            raise HTTPException(status_code=409, detail="audit_export_unavailable")
        if limit < 1 or limit > 1000:
            raise HTTPException(
                status_code=422,
                detail="Audit quarantine export limit must be 1..1000",
            )
        try:
            return studio_audit_sink.export_quarantine(limit=limit).to_public_dict()
        except AuditSinkError as exc:
            raise HTTPException(
                status_code=503,
                detail="audit_quarantine_export_failed",
            ) from exc

    @router.post("/api/studio/audit/quarantine/archive")
    def api_studio_audit_quarantine_archive(
        archive_request: StudioAuditQuarantineArchiveRequest,
        request: Request,
    ) -> dict[str, object]:
        """Write quarantined audit rows into a confined Studio evidence job."""
        if not isinstance(studio_audit_sink, JsonlAuditSink):
            raise HTTPException(status_code=409, detail="audit_export_unavailable")
        try:
            quarantine_export = studio_audit_sink.export_quarantine(
                limit=archive_request.limit
            ).to_public_dict()
        except AuditSinkError as exc:
            raise HTTPException(
                status_code=503,
                detail="audit_quarantine_export_failed",
            ) from exc
        request_id = getattr(request.state, "studio_request_id", None)

        submitted = studio_job_manager.submit_process_task(
            kind="evidence",
            owner="studio-audit-quarantine",
            request_id=request_id if isinstance(request_id, str) else None,
            task_path="sc_neurocore.studio.api.audit_archive_jobs:execute_quarantine_archive_task",
            payload={"quarantine_export": quarantine_export},
        )
        completed = studio_job_manager.wait(
            submitted.job_id,
            timeout_seconds=settings.job_default_timeout_seconds + 1.0,
        )
        if completed.status == "completed" and completed.result is not None:
            result = dict(completed.result)
            result["job_id"] = completed.job_id
            result["artifacts"] = [artifact.to_public_dict() for artifact in completed.artifacts]
            return result
        if completed.status in {"pending", "running", "cancelling"}:
            raise HTTPException(status_code=503, detail="studio_job_wait_exceeded")
        if completed.status == "timed_out":
            raise HTTPException(status_code=504, detail="studio_job_timed_out")
        raise HTTPException(status_code=500, detail="studio_job_failed")

    @router.post("/api/studio/audit/quarantine/archive/validate")
    def api_studio_audit_quarantine_archive_validate(
        validate_request: StudioAuditQuarantineArchiveValidateRequest,
    ) -> dict[str, object]:
        """Validate a path-free quarantine archive before import handling."""
        result = validate_studio_audit_quarantine_archive(
            validate_request.archive,
            manifest_payload=validate_request.manifest,
        ).to_public_dict()
        return cast(dict[str, object], result)

    @router.get("/api/studio/audit/quarantine/archive/retention")
    def api_studio_audit_quarantine_archive_retention(
        retain_latest: int = Query(default=10, ge=1, le=1000),
    ) -> dict[str, object]:
        """Return a path-free quarantine archive retention plan."""
        result = build_studio_audit_quarantine_archive_retention_plan(
            studio_job_manager.list_records(),
            retain_latest=retain_latest,
        ).to_public_dict()
        return cast(dict[str, object], result)

    @router.post("/api/studio/audit/quarantine/archive/restore")
    def api_studio_audit_quarantine_archive_restore(
        restore_request: StudioAuditQuarantineArchiveRestoreRequest,
        request: Request,
    ) -> dict[str, object]:
        """Materialize a validated archive as confined restore artifacts."""
        validation = validate_studio_audit_quarantine_archive(
            restore_request.archive,
            manifest_payload=restore_request.manifest,
        )
        if not validation.valid:
            raise HTTPException(
                status_code=422,
                detail={
                    "errors": list(validation.errors),
                    "schema_version": validation.schema_version,
                },
            )
        request_id = getattr(request.state, "studio_request_id", None)

        submitted = studio_job_manager.submit_process_task(
            kind="evidence",
            owner=STUDIO_AUDIT_QUARANTINE_RESTORE_OWNER,
            request_id=request_id if isinstance(request_id, str) else None,
            task_path="sc_neurocore.studio.api.audit_archive_jobs:execute_quarantine_restore_task",
            payload={"archive": restore_request.archive, "manifest": restore_request.manifest},
        )
        completed = studio_job_manager.wait(
            submitted.job_id,
            timeout_seconds=settings.job_default_timeout_seconds + 1.0,
        )
        if completed.status == "completed" and completed.result is not None:
            result = dict(completed.result)
            result["job_id"] = completed.job_id
            result["artifacts"] = [artifact.to_public_dict() for artifact in completed.artifacts]
            return result
        if completed.status in {"pending", "running", "cancelling"}:
            raise HTTPException(status_code=503, detail="studio_job_wait_exceeded")
        if completed.status == "timed_out":
            raise HTTPException(status_code=504, detail="studio_job_timed_out")
        raise HTTPException(status_code=500, detail="studio_job_failed")

    @router.post("/api/studio/audit/quarantine/archive/purge")
    def api_studio_audit_quarantine_archive_purge(
        purge_request: StudioAuditQuarantineArchivePurgeRequest,
    ) -> dict[str, object]:
        """Purge the prune candidates that were reviewed, and no other archive."""
        result = purge_studio_audit_quarantine_archive_prune_candidates(
            studio_job_manager.list_records(),
            purge_job=studio_job_manager.purge_terminal_record,
            retain_latest=purge_request.retain_latest,
            reviewed_job_ids=purge_request.reviewed_job_ids,
        ).to_public_dict()
        return cast(dict[str, object], result)

    @router.post("/api/studio/evidence/bundle")
    def api_studio_evidence_bundle(
        export_request: StudioEvidenceBundleRequest,
        request: Request,
    ) -> dict[str, object]:
        """Create a path-confined evidence bundle as a Studio worker artifact."""
        project_payload = _bundled_project(export_request)
        job_records = []
        for job_id in export_request.job_ids:
            try:
                job_records.append(studio_job_manager.record(job_id))
            except KeyError as exc:
                raise HTTPException(status_code=404, detail="job_not_found") from exc
        audit_export: dict[str, AuditExportValue] | None = None
        if export_request.include_audit:
            if not isinstance(studio_audit_sink, JsonlAuditSink):
                raise HTTPException(status_code=409, detail="audit_export_unavailable")
            try:
                audit_export = studio_audit_sink.export_recent(
                    limit=export_request.audit_limit
                ).to_public_dict()
            except AuditSinkError as exc:
                raise HTTPException(status_code=503, detail="audit_export_failed") from exc

        request_id = getattr(request.state, "studio_request_id", None)

        try:
            payload = prepare_evidence_process_payload(
                {
                    "project_payload": project_payload,
                    "simulation_payloads": export_request.simulation_results,
                    "analysis_payloads": export_request.analysis_results,
                    "model_scan_payloads": export_request.model_scan_results,
                    "weight_restore_payloads": export_request.weight_restore_results,
                    "weight_restore_attach_payloads": export_request.weight_restore_attach_results,
                    "default_flow_runs": export_request.default_flow_runs,
                    "default_flow_attestations": export_request.default_flow_attestations,
                    "audit_export": audit_export,
                    "command_replay": export_request.command_replay,
                },
                job_records,
                settings.evidence_max_input_bytes,
            )
            submitted = studio_job_manager.submit_process_task(
                kind="evidence",
                owner="studio-evidence",
                request_id=request_id if isinstance(request_id, str) else None,
                task_path="sc_neurocore.studio.api.evidence_jobs:execute_evidence_bundle_task",
                payload=payload,
                seed_inputs=EvidenceSeedInputs(job_records, studio_job_manager.read_artifact),
            )
        except EvidenceRecordRefused as refusal:
            raise HTTPException(422, _refused_record(refusal)) from None
        except EvidenceInputLimitExceeded as exc:
            raise HTTPException(413, "studio_evidence_input_limit_exceeded") from exc
        except StudioJobQueueFull:
            raise
        except (KeyError, ValueError, OSError, StudioJobArtifactUnavailable) as exc:
            raise HTTPException(500, "studio_job_failed") from exc
        completed = studio_job_manager.wait(
            submitted.job_id,
            timeout_seconds=settings.job_default_timeout_seconds + 1.0,
        )
        if completed.status == "completed" and completed.result is not None:
            result = dict(completed.result)
            result["job_id"] = completed.job_id
            result["artifacts"] = [artifact.to_public_dict() for artifact in completed.artifacts]
            return result
        if completed.status in {"pending", "running", "cancelling"}:
            raise HTTPException(status_code=503, detail="studio_job_wait_exceeded")
        if completed.status == "timed_out":
            raise HTTPException(status_code=504, detail="studio_job_timed_out")
        raise HTTPException(status_code=500, detail="studio_job_failed")

    return router
