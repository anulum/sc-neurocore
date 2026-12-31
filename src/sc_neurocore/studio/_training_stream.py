# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio training metric stream

"""Tail training events through per-subscriber fan-out and durable storage."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import nullcontext
import json
import queue
import time

from sc_neurocore.studio._training_control import _get_registered_job, _sync_proxy_job
from sc_neurocore.studio._training_events import (
    TRAINING_EVENT_LOG_SLICE_BYTES,
    _event_from_platform_record,
    _owner_allowed,
    _read_live_training_events,
    _training_status_from_platform_status,
)
from sc_neurocore.studio.platform.jobs_failures import public_job_error
from sc_neurocore.studio.platform.jobs_ledger_schema import TERMINAL_STATUSES
from sc_neurocore.studio.platform.jobs_models import StudioJobRecord
from sc_neurocore.studio.platform.studio_job_service import StudioJobService
from sc_neurocore.studio.platform.training_weights import is_training_run


def _frame(event: dict[str, object]) -> str:
    """Encode one event as a complete Server-Sent Events frame."""
    return f"data: {json.dumps(event, allow_nan=False)}\n\n"


#: Polls a finished proxy job waits for the durable record to seal before the
#: stream states the end from the proxy itself.
PROXY_TERMINAL_GRACE_POLLS = 30


def _event_from_proxy(job: object) -> dict[str, object]:
    """Say how a finished local job ended, from the proxy's own fields."""
    status = getattr(job, "status", "failed")
    if status == "completed":
        final = getattr(job, "final_metrics", None)
        return {
            "event": "completed",
            "data": final if isinstance(final, dict) else {},
            "timestamp": time.time(),
        }
    if status == "stopped":
        return {"event": "stopped", "data": {}, "timestamp": time.time()}
    error = getattr(job, "error", None)
    message = (public_job_error(error) if isinstance(error, str) else None) or "Training failed."
    return {"event": "error", "data": {"message": message}, "timestamp": time.time()}


def _durable_record(job_manager: StudioJobService, job_id: str) -> StudioJobRecord | None:
    """Return the durable record of one job, or ``None`` when the manager holds none."""
    try:
        return job_manager.record(job_id)
    except KeyError:
        return None


def _confirmed_events(
    events: list[dict[str, object]], record: StudioJobRecord
) -> Iterator[dict[str, object]]:
    """Keep progress live and leave terminal diagnostics to the durable record.

    A trainer logs its stop epoch before the manager distinguishes cancellation
    from timeout or failure. Older tasks can finish normally with an explicit
    stopped result and an empty stop frame. Keep that frame and its timestamp.
    """
    status = _training_status_from_platform_status(record.status, record.result)
    for event in events:
        kind = event.get("event")
        if kind in ("error", "interrupted"):
            continue
        if kind == "stopped":
            if record.status == "completed" and status == "stopped" and event.get("data") == {}:
                yield event
        elif kind != "completed" or status == "completed":
            yield event


def _stream_metrics(
    job_id: str,
    job_manager: StudioJobService | None = None,
    *,
    actor: str | None = None,
    is_admin: bool = True,
) -> Iterator[str]:
    """Yield live and retained events with per-subscriber fan-out and owner authz.

    The log of a run that has ended is read to its end, one bounded slice at a time.
    """
    job = _get_registered_job(job_id)
    if job_manager is None and (
        job is None or not _owner_allowed(job.owner, actor=actor, is_admin=is_admin)
    ):
        yield _frame({"event": "error", "data": {"message": "Job not found"}})
        return

    live_event_offset = 0
    live_event_buffer = b""
    finished_polls = 0
    subscription = job._event_hub.subscribe(job.status) if job is not None else nullcontext(None)
    with subscription as sub_queue:
        while True:
            if job_manager is not None:
                record = _durable_record(job_manager, job_id)
                if record is not None and (
                    not is_training_run(record)
                    or not _owner_allowed(record.owner, actor=actor, is_admin=is_admin)
                ):
                    yield _frame({"event": "error", "data": {"message": "Job not found"}})
                    return
                if record is None and (
                    job is None or not _owner_allowed(job.owner, actor=actor, is_admin=is_admin)
                ):
                    yield _frame({"event": "error", "data": {"message": "Job not found"}})
                    return
                if record is not None:
                    if job is not None:
                        _sync_proxy_job(job, record.status, record.error, record.result)
                    slice_start = live_event_offset
                    live_events, live_event_offset, live_event_buffer = _read_live_training_events(
                        job_manager, job_id, offset=live_event_offset, buffer=live_event_buffer
                    )
                    for event in _confirmed_events(live_events, record):
                        yield _frame(event)
                        if event.get("event") in ("completed", "stopped", "error"):
                            return
                    if record.status in TERMINAL_STATUSES:
                        # The record was read before this slice, and a slice that is not full
                        # reached the end of the log: nothing written before the run ended
                        # is left behind it.
                        if live_event_offset - slice_start == TRAINING_EVENT_LOG_SLICE_BYTES:
                            continue
                        yield _frame(
                            _event_from_platform_record(record.status, record.error, record.result)
                        )
                        return
                    if job is None:
                        yield _frame({"event": "heartbeat"})
                        time.sleep(1.0)
                        continue
            # Named invariant (owner ruling 2026-12-18): a missing job already returned or
            # continued above, and a present job always subscribes to a queue; the check
            # narrows the nullcontext(None) type.
            if job is None or sub_queue is None:  # pragma: no cover - named invariant
                yield _frame({"event": "error", "data": {"message": "Job not found"}})
                return
            try:
                event = sub_queue.get(timeout=1.0)
                yield _frame(event)
                if event["event"] in ("completed", "stopped", "error"):
                    return
            except queue.Empty:
                if job.status in ("completed", "stopped", "failed", "interrupted"):
                    finished_polls += 1
                    if job_manager is not None and finished_polls <= PROXY_TERMINAL_GRACE_POLLS:
                        continue
                    if job_manager is not None:
                        yield _frame(_event_from_proxy(job))
                    return
                yield _frame({"event": "heartbeat"})
