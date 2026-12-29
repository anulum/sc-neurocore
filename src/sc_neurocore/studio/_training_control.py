# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio training parent-process control

"""Own the training registry, status, checkpoints, and metric stream."""

from __future__ import annotations

import threading
from typing import Any, cast

from sc_neurocore.studio._training_events import (
    _owner_allowed,
    _training_status_from_platform_status,
)
from sc_neurocore.studio._training_job import TrainingJob
from sc_neurocore.studio.platform.evidence_bundle import JsonValue
from sc_neurocore.studio.platform.jobs import (
    StudioJobRecord,
    StudioJobRejected,
    StudioJobStatus,
)
from sc_neurocore.studio.platform.jobs_ledger_schema import TERMINAL_STATUSES
from sc_neurocore.studio.platform.studio_job_service import StudioJobService
from sc_neurocore.studio.platform.training_checkpoint import (
    build_training_checkpoint,
    import_training_checkpoint_payload,
)
from sc_neurocore.studio.platform.training_evidence import build_training_evidence_summary
from sc_neurocore.studio.platform.training_weights import is_training_run
from sc_neurocore.studio.training_contract import resolve_training_config

_jobs: dict[str, TrainingJob] = {}
_jobs_lock = threading.Lock()


def _register_job(job: TrainingJob) -> None:
    """Register one parent-process job or process-worker proxy."""
    with _jobs_lock:
        _jobs[job.id] = job


def _get_registered_job(job_id: str) -> TrainingJob | None:
    """Return one registered job without exposing the mutable registry."""
    with _jobs_lock:
        return _jobs.get(job_id)


def _training_job_accessible(
    job_id: str,
    job_manager: StudioJobService | None = None,
    *,
    actor: str | None = None,
    is_admin: bool = False,
) -> bool:
    """Return whether ``job_id`` refers to a training job accessible to ``actor``."""
    if job_manager is not None:
        try:
            record = job_manager.record(job_id)
        except KeyError:
            record = None
        if record is not None:
            return is_training_run(record) and _owner_allowed(
                record.owner, actor=actor, is_admin=is_admin
            )
    job = _get_registered_job(job_id)
    return job is not None and _owner_allowed(job.owner, actor=actor, is_admin=is_admin)


def _start_training(
    config: dict[str, Any],
    job_manager: StudioJobService | None = None,
    *,
    owner: str = "studio-training",
    request_id: str | None = None,
) -> dict[str, Any]:
    """Start a process-backed or legacy-thread training job.

    The request is resolved against the training contract first, so a dataset,
    surrogate or layer width the Studio cannot run is refused here — before a
    job id exists, before a sandbox is allocated and before any tensor is
    built. What is submitted is the resolved configuration, so the run and the
    checkpoint cannot describe different networks.

    Parameters
    ----------
    config : dict[str, Any]
        Raw training request payload.
    job_manager : StudioJobService | None, default=None
        Durable job manager for process-backed execution.
    owner : str, default="studio-training"
        Authenticated actor identifier stamped onto the job record and proxy.
    request_id : str | None, default=None
        Optional caller request identifier forwarded to the job ledger.

    Returns
    -------
    dict[str, Any]
        The assigned job identifier and the initial running status.

    Raises
    ------
    TrainingConfigError
        The request names something unsupported.
    """
    resolved = resolve_training_config(config)
    if resolved.event_data is not None:
        from sc_neurocore.studio._event_training_runtime import verify_event_training_data

        verify_event_training_data(resolved.event_data)
    config = dict(resolved.to_public_dict())
    if job_manager is not None:
        from sc_neurocore.studio.platform.training_process import TRAINING_PROCESS_TASK

        record = job_manager.submit_process_task(
            kind="training",
            owner=owner,
            request_id=request_id,
            task_path=TRAINING_PROCESS_TASK,
            payload=config,
            training_config=config,
        )
        proxy = TrainingJob(config, job_id=record.job_id)
        proxy.owner = owner
        proxy.status = "running"
        _register_job(proxy)
        return {"job_id": record.job_id, "status": "running"}

    job = TrainingJob(config)
    job.owner = owner
    _register_job(job)
    job.start()
    return {"job_id": job.id, "status": "running"}


def _stop_training(
    job_id: str,
    job_manager: StudioJobService | None = None,
    *,
    actor: str | None = None,
    is_admin: bool = True,
) -> dict[str, Any]:
    """Request cooperative stop, or report the state the run already reached.

    A run that finished between the operator reading the page and pressing
    Stop is not an error. Reporting ``stopping`` for it would be worse than an
    error: it would say the request had taken effect on a run nothing can
    still affect. The status the job actually reached is returned instead.
    With a manager, a persisted training record remains stoppable after the
    process-local proxy is lost; another job, also the one that restores the
    weights of a run, is not a training run.

    Parameters
    ----------
    job_id : str
        Training Monitor job identifier.
    job_manager : StudioJobService | None, default=None
        Durable job manager owning persisted training records.
    actor : str | None, default=None
        Requesting principal identifier checked against job ownership.
    is_admin : bool, default=True
        Whether the caller holds administrative access. Defaults to ``True``
        only for direct unauthenticated local Python facade callers; HTTP
        routes always pass explicit principal roles from ``_request_access``.

    Returns
    -------
    dict[str, Any]
        The job identifier and its stop or terminal status, or a lookup error.
        A completed task that reports a stopped training run returns ``stopped``.

    Raises
    ------
    StudioJobRejected
        A refused cancellation resolves to an inconsistent job kind or state.
    """
    job = _get_registered_job(job_id)
    if job_manager is not None:
        try:
            record = job_manager.record(job_id)
        except KeyError:
            if job is None or not _owner_allowed(job.owner, actor=actor, is_admin=is_admin):
                return {"error": f"Job {job_id} not found"}
        else:
            if not is_training_run(record) or not _owner_allowed(
                record.owner, actor=actor, is_admin=is_admin
            ):
                return {"error": f"Job {job_id} not found"}
            if record.status == "unknown":
                return {"job_id": job_id, "status": "unknown"}
    elif job is None or not _owner_allowed(job.owner, actor=actor, is_admin=is_admin):
        return {"error": f"Job {job_id} not found"}
    if job is not None:
        job.stop()
    if job_manager is None:
        return {"job_id": job_id, "status": "stopping"}
    without_record: dict[str, Any] = (
        {"error": f"Job {job_id} not found"}
        if job is None
        else {"job_id": job_id, "status": "stopping"}
    )
    try:
        record = job_manager.cancel(job_id)
    except KeyError:
        return without_record
    except StudioJobRejected:
        try:
            record = job_manager.record(job_id)
        except KeyError:
            # The run had ended, and its record was purged after the refusal.
            return without_record
        if record.kind != "training" or record.status not in TERMINAL_STATUSES | {"unknown"}:
            # Named invariant (owner ruling 2026-12-18): a cancellation is refused only for a job
            # of unknown state, and the ledger lets such a job change to nothing but an end.
            raise  # pragma: no cover - named invariant
    if record.status == "unknown":
        return {"job_id": job_id, "status": "unknown"}
    if record.status in TERMINAL_STATUSES:
        return {
            "job_id": job_id,
            "status": _training_status_from_platform_status(record.status, record.result),
        }
    return {"job_id": job_id, "status": "stopping"}


def _get_training_status(
    job_id: str,
    job_manager: StudioJobService | None = None,
    *,
    actor: str | None = None,
    is_admin: bool = True,
) -> dict[str, Any]:
    """Return path-free status for a local job or persisted platform record."""
    job = _get_registered_job(job_id)
    if job is None:
        if job_manager is not None:
            try:
                record = job_manager.record(job_id)
            except KeyError:
                pass
            else:
                if not is_training_run(record) or not _owner_allowed(
                    record.owner, actor=actor, is_admin=is_admin
                ):
                    return {"error": f"Job {job_id} not found"}
                return _status_from_platform_record(
                    record,
                    evidence_summary=build_training_evidence_summary(
                        record, job_manager.read_artifact
                    ),
                )
        return {"error": f"Job {job_id} not found"}
    if job_manager is not None:
        try:
            record = job_manager.record(job_id)
        except KeyError:
            if not _owner_allowed(job.owner, actor=actor, is_admin=is_admin):
                return {"error": f"Job {job_id} not found"}
            return job._public_status()
        if not is_training_run(record) or not _owner_allowed(
            record.owner, actor=actor, is_admin=is_admin
        ):
            return {"error": f"Job {job_id} not found"}
        _sync_proxy_job(job, record.status, record.error, record.result)
        return _status_with_evidence_summary(
            job._public_status(),
            record,
            build_training_evidence_summary(record, job_manager.read_artifact),
        )
    if not _owner_allowed(job.owner, actor=actor, is_admin=is_admin):
        return {"error": f"Job {job_id} not found"}
    return job._public_status()


def _list_jobs(
    job_manager: StudioJobService | None = None,
    *,
    actor: str | None = None,
    is_admin: bool = True,
) -> list[dict[str, Any]]:
    """Return durable training summaries, or the legacy local registry."""
    if job_manager is not None:
        records = (
            job_manager.list_records()
            if is_admin or actor is None
            else job_manager.list_records(actor=actor)
        )
        return [
            {
                "job_id": r.job_id,
                "status": _training_status_from_platform_status(r.status, r.result),
                "config": r.training_config,
                "artifacts": _training_artifacts(r),
            }
            for r in records
            if is_training_run(r) and _owner_allowed(r.owner, actor=actor, is_admin=is_admin)
        ]
    with _jobs_lock:
        return [
            {"job_id": job.id, "status": job.status, "config": job.config}
            for job in _jobs.values()
            if _owner_allowed(job.owner, actor=actor, is_admin=is_admin)
        ]


def _export_training_checkpoint(
    job_id: str,
    job_manager: StudioJobService | None = None,
    *,
    actor: str | None = None,
    is_admin: bool = True,
) -> dict[str, Any]:
    """Build a checkpoint from a retained training record after proxy loss."""
    job = _get_registered_job(job_id)
    record: StudioJobRecord | None = None
    if job_manager is not None:
        try:
            record = job_manager.record(job_id)
        except KeyError:
            pass
        else:
            if not is_training_run(record) or not _owner_allowed(
                record.owner, actor=actor, is_admin=is_admin
            ):
                return {"error": f"Job {job_id} not found"}
    if record is None and (
        job is None or not _owner_allowed(job.owner, actor=actor, is_admin=is_admin)
    ):
        return {"error": f"Job {job_id} not found"}
    config = record.training_config if record is not None else None
    if config is None and job is not None:
        config = job.config
    if config is None:
        return {"error": f"Job {job_id} has no retained training configuration"}
    status = _get_training_status(job_id, job_manager, actor=actor, is_admin=is_admin)
    final_metrics = status.get("final_metrics")
    evidence_summary = status.get("evidence_summary")
    weight_checkpoint = status.get("weight_checkpoint")
    checkpoint = build_training_checkpoint(
        job_id=job_id,
        config=config,
        status=str(status.get("status", job.status if job is not None else "unknown")),
        final_metrics=final_metrics if isinstance(final_metrics, dict) else None,
        evidence_summary=evidence_summary if isinstance(evidence_summary, dict) else None,
        weight_checkpoint=weight_checkpoint if isinstance(weight_checkpoint, dict) else None,
    )
    return checkpoint.to_public_dict()


def _import_training_checkpoint(data: dict[str, Any]) -> dict[str, Any]:
    """Validate and import one portable Training Monitor checkpoint."""
    return import_training_checkpoint_payload(data)


def _sync_proxy_job(
    job: TrainingJob,
    platform_status: StudioJobStatus,
    platform_error: str | None,
    platform_result: dict[str, object] | None,
) -> None:
    """Update a parent-process proxy from platform terminal state."""
    if platform_status == "completed":
        job.status = _training_status_from_platform_status(platform_status, platform_result)
        final_metrics = (platform_result or {}).get("final_metrics")
        if isinstance(final_metrics, dict):
            job.final_metrics = dict(final_metrics)
        weight_checkpoint = (platform_result or {}).get("weight_checkpoint")
        if isinstance(weight_checkpoint, dict):
            job.weight_checkpoint = cast(dict[str, JsonValue], dict(weight_checkpoint))
        verdict = (platform_result or {}).get("preregistration_verdict")
        if isinstance(verdict, dict):
            job.preregistration_verdict = dict(verdict)
        return
    if platform_status in ("cancelled", "cancelling", "timed_out"):
        job.status = "stopped"
        job.error = platform_error
        return
    if platform_status == "failed":
        job.status = "failed"
        job.error = platform_error
    if platform_status in {"interrupted", "unknown"}:
        job.status = platform_status
        job.error = platform_error


def _status_from_platform_record(
    record: StudioJobRecord,
    *,
    evidence_summary: dict[str, object] | None = None,
) -> dict[str, Any]:
    """Return Training Monitor status derived from a platform record."""
    platform_result = record.result if isinstance(record.result, dict) else None
    final_metrics = (platform_result or {}).get("final_metrics")
    weight_checkpoint = (platform_result or {}).get("weight_checkpoint")
    verdict = (platform_result or {}).get("preregistration_verdict")
    return _status_with_evidence_summary(
        {
            "error": record.public_error,
            "final_metrics": final_metrics if isinstance(final_metrics, dict) else None,
            "job_id": record.job_id,
            "preregistration_verdict": verdict if isinstance(verdict, dict) else None,
            "status": _training_status_from_platform_status(record.status, record.result),
            "weight_checkpoint": weight_checkpoint if isinstance(weight_checkpoint, dict) else None,
        },
        record,
        evidence_summary,
    )


def _training_artifacts(record: StudioJobRecord) -> list[dict[str, int | str]] | None:
    """Return registered files only once the supervisor has closed the run.

    The monitor calls both a pending stop and a finished cancellation "stopped".
    Only the ledger can distinguish an unfinished inventory from an empty one.
    """
    if record.status not in TERMINAL_STATUSES:
        return None
    return [artifact.to_public_dict() for artifact in record.artifacts]


def _status_with_evidence_summary(
    status: dict[str, Any],
    record: StudioJobRecord,
    evidence_summary: dict[str, object] | None,
) -> dict[str, Any]:
    """Attach registered files and any evidence summary to a public status."""
    result = {**status, "artifacts": _training_artifacts(record)}
    if evidence_summary is not None:
        result["evidence_summary"] = evidence_summary
    return result
