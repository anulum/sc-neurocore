# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Studio thread job supervision

"""Submission and bounded supervision for in-process Studio thread jobs."""

from __future__ import annotations

import json
import math
import secrets
import sqlite3
import threading
import time
from collections.abc import Mapping
from pathlib import Path

from sc_neurocore.studio.platform.jobs_context import StudioJobContext
from sc_neurocore.studio.platform.jobs_failures import authored_job_error, job_failure
from sc_neurocore.studio.platform.jobs_ledger_schema import StudioJobLedgerCorrupt
from sc_neurocore.studio.platform.jobs_manager_state import _StudioJobManagerState
from sc_neurocore.studio.platform.jobs_models import (
    StudioJobCancelled,
    StudioJobRecord,
    StudioJobRefused,
    StudioJobTask,
)
from sc_neurocore.studio.platform.jobs_paths import _resolve_job_directory

#: How long a cancelled thread task is given to notice and unwind before its
#: worker is reported as still running.
COOPERATIVE_STOP_SECONDS = 1.0


def _submit_thread_job(
    manager: _StudioJobManagerState,
    *,
    kind: str,
    owner: str,
    request_id: str | None,
    task: StudioJobTask,
    timeout_seconds: float | None,
    workspace: str | None = None,
    idempotency_key: str | None = None,
    experiment_sha256: str | None = None,
    admission: Mapping[str, object] | None = None,
) -> StudioJobRecord:
    """Submit one local task to the bounded thread supervisor.

    An idempotency key already admitted for this actor and workspace returns
    the earlier job untouched: the work runs once, however often the request
    arrives.
    """
    if kind not in manager._allowed_kinds:
        raise StudioJobRefused(f"Studio job kind '{kind}' is not allowed.")
    timeout = manager._default_timeout_seconds if timeout_seconds is None else timeout_seconds
    if not math.isfinite(timeout) or timeout <= 0:
        raise StudioJobRefused("Studio job timeout must be finite and positive.")
    job_id = f"sj_{secrets.token_hex(8)}"
    # A slot first: a job that cannot run yet must not appear in the ledger as
    # one that did, and a refused submission never happened at all.
    submission = manager._admission.admit(
        job_id=job_id,
        kind=kind,
        actor=owner,
        workspace=workspace or manager._default_workspace,
        request_id=request_id,
        idempotency_key=idempotency_key,
        experiment_sha256=experiment_sha256,
        admission=admission,
        execution_model="thread",
    )
    if submission.duplicate:
        return submission.record
    try:
        work_dir = _resolve_job_directory(
            root=manager._root,
            job_id=job_id,
            error_message="Studio job path escapes the job root.",
        )
        work_dir.mkdir(parents=True, exist_ok=False)
        cancel_event = threading.Event()
        done_event = threading.Event()
        with manager._lock:
            manager._done_events[job_id] = done_event
            manager._cancel_events[job_id] = cancel_event
        supervisor = threading.Thread(
            target=manager._run_supervised,
            args=(job_id, work_dir, cancel_event, done_event, task, timeout),
            daemon=True,
        )
        manager._activity.track(supervisor, cancel_event)
        supervisor.start()
    except Exception as exc:
        # ``Thread.start`` raises an ``Exception`` only before a thread exists,
        # so no supervisor owns this job and the slot is released here.
        manager._update(
            job_id,
            status="failed",
            error=job_failure(
                exc, fallback="Studio job could not start.", prefix="Studio job could not start: "
            ),
            finished_at_utc=manager._timestamp_utc(),
        )
        with manager._lock:
            done = manager._done_events.get(job_id)
        if done is not None:
            done.set()
        raise
    return submission.record


def _run_thread_supervised(
    manager: _StudioJobManagerState,
    job_id: str,
    work_dir: Path,
    cancel_event: threading.Event,
    done_event: threading.Event,
    task: StudioJobTask,
    timeout_seconds: float,
) -> None:
    """Run one task in a daemon thread and persist its terminal state."""
    context = StudioJobContext(
        job_id=job_id,
        work_dir=work_dir,
        cancel_event=cancel_event,
        max_artifact_bytes=manager._max_artifact_bytes,
    )
    result_box: dict[str, dict[str, object]] = {}
    error_box: dict[str, BaseException] = {}
    manager._update(job_id, status="running", started_at_utc=manager._timestamp_utc())

    def target() -> None:
        try:
            result = task(context)
            json.dumps(result, allow_nan=False)
            result_box["result"] = result
        # Any failure, including a BaseException, is persisted as the job's failure state.
        except BaseException as exc:
            error_box["error"] = exc

    startup_error: Exception | None = None
    worker = threading.Thread(target=target, daemon=True)
    try:
        manager._activity.track(worker, cancel_event)
        worker.start()
    except Exception as exc:
        if worker.ident is not None:
            # The worker may acknowledge this request by raising StudioJobCancelled.
            # Keep the original failure separate from its response to cancellation.
            startup_error = exc
            cancel_event.set()
        else:
            try:
                manager._update(
                    job_id,
                    status="failed",
                    error=job_failure(
                        exc,
                        fallback="Studio worker could not start.",
                        prefix="Studio worker could not start: ",
                    ),
                    finished_at_utc=manager._timestamp_utc(),
                    artifacts=context.artifacts,
                )
            finally:
                done_event.set()
            return
    deadline = time.monotonic() + timeout_seconds
    while worker.is_alive():
        try:
            observed = manager._ledger.record(job_id)
        except (sqlite3.Error, KeyError, StudioJobLedgerCorrupt) as exc:
            cancel_event.set()
            worker.join(COOPERATIVE_STOP_SECONDS)
            stopped = not worker.is_alive()
            if not stopped:
                manager._note_unreaped_worker(job_id)
            try:
                manager._update(
                    job_id,
                    status="failed",
                    error=job_failure(
                        exc,
                        fallback=f"Studio cancellation observation failed. Worker stopped: {stopped}.",
                        prefix="Studio cancellation observation failed: ",
                        suffix=f". Worker stopped: {stopped}.",
                    ),
                    finished_at_utc=manager._timestamp_utc(),
                    artifacts=context.artifacts,
                )
            finally:
                done_event.set()
            return
        if observed.status == "cancelling":
            cancel_event.set()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        worker.join(min(0.05, remaining))
    if worker.is_alive():
        cancel_event.set()
        worker.join(max(min(timeout_seconds, COOPERATIVE_STOP_SECONDS), COOPERATIVE_STOP_SECONDS))
        # A thread cannot be killed. If the task never consults
        # ``context.cancelled`` it is still running now, and saying only
        # "timed out" would report an end that did not happen. Say both.
        stopped = not worker.is_alive()
        if not stopped:
            manager._note_unreaped_worker(job_id)
        manager._update(
            job_id,
            status="timed_out",
            error=authored_job_error(
                "Studio job exceeded its timeout."
                if stopped
                else (
                    "Studio job exceeded its timeout, and its worker did not stop: the task "
                    "does not check for cancellation, so it is still running. Uncooperative "
                    "work must be submitted as a process job, which can be reaped."
                )
            ),
            finished_at_utc=manager._timestamp_utc(),
            artifacts=context.artifacts,
        )
        done_event.set()
        return
    error = startup_error if startup_error is not None else error_box.get("error")
    if isinstance(error, StudioJobCancelled):
        manager._update(
            job_id,
            status="cancelled",
            finished_at_utc=manager._timestamp_utc(),
            artifacts=context.artifacts,
        )
    elif error is not None:
        manager._update(
            job_id,
            status="failed",
            error=job_failure(error),
            finished_at_utc=manager._timestamp_utc(),
            artifacts=context.artifacts,
        )
    else:
        manager._update(
            job_id,
            status="completed",
            result=result_box.get("result", {}),
            finished_at_utc=manager._timestamp_utc(),
            artifacts=context.artifacts,
        )
    done_event.set()
