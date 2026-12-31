# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio API runtime context

"""Own the state shared by Studio middleware and responsibility routers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NoReturn, cast

from fastapi import FastAPI, HTTPException

from sc_neurocore.studio.api.analysis_guards import _analysis_budget_from_settings
from sc_neurocore.studio.api.decisions import RecordedDecisions
from sc_neurocore.studio.platform import (
    AnalysisBudget,
    AuditSink,
    CapabilityRegistry,
    InMemoryAuditSink,
    JsonlAuditSink,
    PolicyGateway,
    RoutePolicyRegistry,
    StudioBrowserLoginThrottle,
    StudioBrowserSessionManager,
    StudioIdentityAuthenticator,
    StudioJobManager,
    StudioProcessJobPayload,
    StudioRuntimeSettings,
    build_default_studio_capability_registry,
    build_default_studio_route_policy_registry,
    build_default_studio_runtime_settings,
    load_studio_identity_store,
)
from sc_neurocore.studio.platform.api_process_lock import hold_identity_store
from sc_neurocore.studio.platform.jobs_models import StudioJobRecord
from sc_neurocore.studio.platform.jobs_worker_refusals import HOST_TOO_BUSY
from sc_neurocore.studio.platform.storage_configuration import StorageBoundaryConfiguration
from sc_neurocore.studio.platform.storage_launcher_client_settings import LauncherClientSettings
from sc_neurocore.studio.platform.storage_mode import require_available_storage
from sc_neurocore.studio.platform.storage_preflight import require_isolated_preflight
from sc_neurocore.studio.platform.studio_job_service import StudioJobService
from sc_neurocore.studio.platform.worker_host import require_worker_host
from sc_neurocore.studio.synthesis import EdaProcessLimits
from sc_neurocore.studio.project_paths import resolve_studio_project_root
from sc_neurocore.studio.workspace_upgrade import keep_projects_before_owners

DEFAULT_STUDIO_JOB_KINDS = frozenset(
    {"analysis", "compiler", "evidence", "model_scan", "synthesis", "training"}
)


@dataclass(slots=True)
class StudioApiContext:
    """Hold the collaborators shared across Studio route responsibilities."""

    app: FastAPI
    settings: StudioRuntimeSettings
    analysis_budget: AnalysisBudget
    studio_capabilities: CapabilityRegistry
    studio_route_policies: RoutePolicyRegistry
    studio_audit_sink: AuditSink
    studio_identity_authenticator: StudioIdentityAuthenticator | None
    studio_browser_session_manager: StudioBrowserSessionManager
    studio_browser_login_throttle: StudioBrowserLoginThrottle
    studio_job_manager: StudioJobService
    studio_policy_gateway: PolicyGateway
    eda_process_limits: EdaProcessLimits
    studio_decisions: RecordedDecisions = field(init=False)

    def __post_init__(self) -> None:
        """Put the recorded decisions in front of the gateway."""
        self.studio_decisions = RecordedDecisions(self.studio_policy_gateway)

    def finish_studio_process_job(
        self,
        *,
        kind: str,
        owner: str,
        task_path: str,
        payload: StudioProcessJobPayload,
        seed_inputs: Mapping[str, bytes] | None = None,
    ) -> StudioJobRecord:
        """Run one importable task through the bounded process worker to its end.

        Parameters
        ----------
        kind : str
            The job kind the process is admitted as.
        owner : str
            Who the job belongs to in the ledger.
        task_path : str
            Import path of the task.
        payload : StudioProcessJobPayload
            The task's input.
        seed_inputs : Mapping[str, bytes] | None, default=None
            Files that the worker finds below its folder of inputs.

        Returns
        -------
        StudioJobRecord
            The final record, also of a job that failed, was cancelled or timed out.
            A job that has not ended in time, or that the host was too busy to start,
            is refused with HTTP 503.
        """
        submitted = self.studio_job_manager.submit_process_task(
            kind=kind,
            owner=owner,
            request_id=None,
            task_path=task_path,
            payload=payload,
            seed_inputs=seed_inputs,
        )
        ended = self.studio_job_manager.wait(
            submitted.job_id,
            timeout_seconds=self.settings.job_wait_seconds,
        )
        if ended.status in {"pending", "running", "cancelling"} or _host_was_too_busy(ended):
            _refuse_incomplete_job(ended)
        return ended

    def run_studio_process_job_sync(
        self,
        *,
        kind: str,
        owner: str,
        task_path: str,
        payload: StudioProcessJobPayload,
        include_job_receipt: bool = False,
    ) -> dict[str, Any]:
        """Run one importable task through the bounded process worker.

        Parameters
        ----------
        kind : str
            The job kind the process is admitted as.
        owner : str
            Who the job belongs to in the ledger.
        task_path : str
            Import path of the task.
        payload : StudioProcessJobPayload
            The task's input.
        include_job_receipt : bool, default=False
            Attach a path-free ``studio_job_receipt`` from the exact completed
            record. The default preserves existing caller response shapes.

        Returns
        -------
        dict[str, Any]
            Worker result, optionally with job identity and artifact digests.
            The receipt is response metadata; stored result bytes are unchanged.
        """
        completed = self.finish_studio_process_job(
            kind=kind, owner=owner, task_path=task_path, payload=payload
        )
        if completed.status != "completed" or completed.result is None:
            _refuse_incomplete_job(completed)
        if include_job_receipt:
            return {**completed.result, "studio_job_receipt": _job_receipt(completed)}
        return cast(dict[str, Any], completed.result)


def _job_receipt(completed: StudioJobRecord) -> dict[str, Any]:
    """Return the path-free receipt of a completed process job.

    Parameters
    ----------
    completed : StudioJobRecord
        The completed job record.

    Returns
    -------
    dict[str, Any]
        Schema version, job identity, kind, status, and the public digest of
        every artifact.
    """
    return {
        "schema_version": "studio.job-receipt.v1",
        "job_id": completed.job_id,
        "kind": completed.kind,
        "status": completed.status,
        "artifacts": [artifact.to_public_dict() for artifact in completed.artifacts],
    }


def _host_was_too_busy(ended: StudioJobRecord) -> bool:
    """Say whether a job failed because its worker could not start in time.

    Parameters
    ----------
    ended : StudioJobRecord
        The job's record when the wait ended.

    Returns
    -------
    bool
        ``True`` for that failure alone: the task did not run, so it says nothing
        about the request, and the same request may succeed.
    """
    return ended.status == "failed" and ended.public_error == HOST_TOO_BUSY


def _refuse_incomplete_job(ended: StudioJobRecord) -> NoReturn:
    """Refuse a synchronous process job that did not complete with a result.

    Parameters
    ----------
    ended : StudioJobRecord
        The job's record when the wait ended.

    Raises
    ------
    HTTPException
        503 while the job is still pending, running or cancelling, and with the
        public reason and the id of a job that the host was too busy to start;
        504 when it timed out; 500 otherwise, also for a completed job without a
        result, with the public reason of the job and its id.
    """
    if ended.status in {"pending", "running", "cancelling"}:
        raise HTTPException(503, "studio_job_wait_exceeded")
    if ended.status == "timed_out":
        raise HTTPException(504, "studio_job_timed_out")
    busy = _host_was_too_busy(ended)
    raise HTTPException(
        503 if busy else 500,
        {
            "error": "studio_host_too_busy" if busy else "studio_job_failed",
            "message": ended.public_error or f"Studio job ended as {ended.status}.",
            "job_id": ended.job_id,
        },
    )


def completed_job_response(ended: StudioJobRecord) -> dict[str, object]:
    """Return the result of a job together with its id and its artifacts.

    Parameters
    ----------
    ended : StudioJobRecord
        The job's record when the wait ended.

    Returns
    -------
    dict[str, object]
        The result of the worker, ``job_id``, and the public digest of every artifact.

    Raises
    ------
    HTTPException
        As a synchronous process job refuses, if the job has no result.
    """
    if ended.status != "completed" or ended.result is None:
        _refuse_incomplete_job(ended)
    return {
        **ended.result,
        "job_id": ended.job_id,
        "artifacts": [artifact.to_public_dict() for artifact in ended.artifacts],
    }


def _build_audit_sink(settings: StudioRuntimeSettings) -> AuditSink:
    """Return the JSONL audit sink at the configured path, or an in-memory one.

    Parameters
    ----------
    settings : StudioRuntimeSettings
        The validated runtime settings.

    Returns
    -------
    AuditSink
        The sink that records every policy decision.
    """
    if settings.audit_log_path is None:
        return InMemoryAuditSink()
    return JsonlAuditSink(
        Path(settings.audit_log_path),
        rotation_bytes=settings.audit_rotation_bytes,
        retained_files=settings.audit_retained_files,
    )


def _build_identity(settings: StudioRuntimeSettings) -> StudioIdentityAuthenticator | None:
    """Return the identity authenticator and hold its store, or ``None`` without a store.

    Sessions and login throttles live in this process: one process serves the
    store, and another that tries is refused.

    Parameters
    ----------
    settings : StudioRuntimeSettings
        The validated runtime settings.

    Returns
    -------
    StudioIdentityAuthenticator | None
        The authenticator over the loaded store, or ``None`` when no identity
        file is configured.
    """
    if settings.identity_file_path is None:
        return None
    path = Path(settings.identity_file_path)
    authenticator = StudioIdentityAuthenticator(load_studio_identity_store(path))
    hold_identity_store(path)
    return authenticator


def _build_browser_guards(
    settings: StudioRuntimeSettings,
) -> tuple[StudioBrowserSessionManager, StudioBrowserLoginThrottle]:
    """Return the browser session manager and the login throttle the settings bound.

    Parameters
    ----------
    settings : StudioRuntimeSettings
        The validated runtime settings.

    Returns
    -------
    tuple[StudioBrowserSessionManager, StudioBrowserLoginThrottle]
        The session manager and the login throttle.
    """
    sessions = StudioBrowserSessionManager(
        ttl_seconds=settings.browser_session_ttl_seconds,
        max_sessions=settings.browser_max_sessions,
        max_sessions_per_principal=settings.browser_max_sessions_per_principal,
    )
    throttle = StudioBrowserLoginThrottle(
        max_failed_attempts=settings.browser_login_max_failures,
        failure_window_seconds=settings.browser_login_failure_window_seconds,
        cooldown_seconds=settings.browser_login_cooldown_seconds,
        max_buckets=settings.browser_login_max_buckets,
        max_buckets_per_client=settings.browser_login_max_buckets_per_client,
    )
    return sessions, throttle


def _build_job_manager(
    settings: StudioRuntimeSettings,
    isolated: tuple[StorageBoundaryConfiguration, LauncherClientSettings] | None,
) -> StudioJobService:
    """Return the job manager for the storage mode and the configured root.

    In isolated mode every durable job operation goes to the storage authority,
    and this process owns no job root and no ledger. Otherwise a configured
    root is durable: its ledger outlives the process, and recovery reconciles
    what a departed supervisor left behind. An unconfigured root is scratch,
    private to this process; one fixed path under the system temp directory
    would be shared by every Studio on the host, accumulating another run's
    records, and on a multi-user machine owned by whichever user made it first.

    Parameters
    ----------
    settings : StudioRuntimeSettings
        The validated runtime settings.
    isolated : tuple[StorageBoundaryConfiguration, LauncherClientSettings] | None
        The storage boundary and launcher settings the isolated preflight
        accepted, or ``None`` outside isolated mode.

    Returns
    -------
    StudioJobService
        The job manager the routers submit to.
    """
    if isolated is not None:
        from sc_neurocore.studio.platform.storage_isolated_runtime import build_isolated_job_manager

        return build_isolated_job_manager(
            *isolated,
            allowed_kinds=DEFAULT_STUDIO_JOB_KINDS,
            default_timeout_seconds=settings.job_default_timeout_seconds,
            max_artifact_bytes=settings.job_max_artifact_bytes,
        )
    configured = settings.job_root_path is not None
    return StudioJobManager(
        root=Path(settings.job_root_path) if settings.job_root_path is not None else None,
        allowed_kinds=DEFAULT_STUDIO_JOB_KINDS,
        default_timeout_seconds=settings.job_default_timeout_seconds,
        max_artifact_bytes=settings.job_max_artifact_bytes,
        configured=configured,
        recording_limits=settings.recording_limits,
    )


def _assemble_context(
    app: FastAPI,
    settings: StudioRuntimeSettings,
    isolated: tuple[StorageBoundaryConfiguration, LauncherClientSettings] | None,
) -> StudioApiContext:
    """Build every collaborator, in the order startup has always made them.

    Parameters
    ----------
    app : FastAPI
        The application the context belongs to.
    settings : StudioRuntimeSettings
        The validated runtime settings.
    isolated : tuple[StorageBoundaryConfiguration, LauncherClientSettings] | None
        The accepted isolated preflight, or ``None`` outside isolated mode.

    Returns
    -------
    StudioApiContext
        The shared runtime state.
    """
    analysis_budget = _analysis_budget_from_settings(settings)
    capabilities = build_default_studio_capability_registry()
    route_policies = build_default_studio_route_policy_registry()
    audit_sink = _build_audit_sink(settings)
    identity = _build_identity(settings)
    sessions, throttle = _build_browser_guards(settings)
    return StudioApiContext(
        app=app,
        settings=settings,
        analysis_budget=analysis_budget,
        studio_capabilities=capabilities,
        studio_route_policies=route_policies,
        studio_audit_sink=audit_sink,
        studio_identity_authenticator=identity,
        studio_browser_session_manager=sessions,
        studio_browser_login_throttle=throttle,
        studio_job_manager=_build_job_manager(settings, isolated),
        studio_policy_gateway=PolicyGateway(audit_sink=audit_sink),
        eda_process_limits=EdaProcessLimits(
            cpu_seconds=settings.eda_process_cpu_seconds,
            address_space_bytes=settings.eda_process_memory_bytes,
            wall_seconds=settings.eda_process_wall_seconds,
        ),
    )


def _expose_on_app_state(app: FastAPI, context: StudioApiContext) -> None:
    """Put the settings and every shared collaborator on the app state, where routers read them.

    Parameters
    ----------
    app : FastAPI
        The application whose state receives them.
    context : StudioApiContext
        The shared runtime state.
    """
    app.state.studio_runtime_settings = context.settings
    app.state.studio_capabilities = context.studio_capabilities
    app.state.studio_route_policies = context.studio_route_policies
    app.state.studio_audit_sink = context.studio_audit_sink
    app.state.studio_identity_authenticator = context.studio_identity_authenticator
    app.state.studio_browser_session_manager = context.studio_browser_session_manager
    app.state.studio_browser_login_throttle = context.studio_browser_login_throttle
    app.state.studio_job_manager = context.studio_job_manager
    app.state.studio_policy_gateway = context.studio_policy_gateway


def build_studio_api_context(
    app: FastAPI,
    runtime_settings: StudioRuntimeSettings | None = None,
) -> StudioApiContext:
    """Build and expose the collaborators used by Studio routers.

    Parameters
    ----------
    app : FastAPI
        FastAPI application receiving the collaborators in its state.
    runtime_settings : StudioRuntimeSettings | None, default=None
        Optional validated settings override.

    Returns
    -------
    StudioApiContext
        Shared mutable runtime state.

    Notes
    -----
    An unusable process-wide project directory is refused with
    ``StudioProjectRootRefused`` before any collaborator or persistent state exists. A server
    with accounts first copies the projects of a version that stored no owner; when that is
    impossible, ``ProjectCopyRefused`` ends the start.
    """
    require_worker_host()
    settings = runtime_settings or build_default_studio_runtime_settings()
    project_root = resolve_studio_project_root()
    require_available_storage(settings.storage_mode)
    # Isolated startup is checked before any collaborator or file exists.
    isolated = require_isolated_preflight(settings) if settings.storage_mode == "isolated" else None
    if settings.enforce_route_policies:
        keep_projects_before_owners(project_root)
    context = _assemble_context(app, settings, isolated)
    _expose_on_app_state(app, context)
    return context
