# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio training event and status codecs

"""Encode persisted training events and adapt platform terminal states."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager, suppress
import json
import math
import queue
import threading
import time
from typing import Any, cast

from sc_neurocore.studio.platform.jobs import StudioJobStatus
from sc_neurocore.studio.platform.jobs_failures import public_job_error
from sc_neurocore.studio.platform.jobs_worker_refusals import worker_job_error
from sc_neurocore.studio.platform.studio_job_service import StudioJobService

TRAINING_EVENT_LOG_ARTIFACT_PATH = "training/events.jsonl"
#: Bytes of the event log that one read takes, so that no reader holds a long log whole.
TRAINING_EVENT_LOG_SLICE_BYTES = 64 * 1024

_TRAINING_STATUS_BY_PLATFORM_STATUS: dict[StudioJobStatus, str] = {
    "pending": "running",
    "running": "running",
    "completed": "completed",
    "failed": "failed",
    "cancelling": "stopped",
    "cancelled": "stopped",
    "timed_out": "stopped",
    "interrupted": "interrupted",
    "unknown": "unknown",
}


def _training_status_from_platform_status(
    platform_status: StudioJobStatus, platform_result: dict[str, object] | None
) -> str:
    """Respect an explicit training stop inside a successfully returned task.

    Older wrappers return a result when the trainer stops. Only a completed
    wrapper can refine its outcome this way. A failure or interruption of
    the task itself remains authoritative.
    """
    if (
        platform_status == "completed"
        and (platform_result or {}).get("training_status") == "stopped"
    ):
        return "stopped"
    return _TRAINING_STATUS_BY_PLATFORM_STATUS[platform_status]


def _event_from_platform_record(
    platform_status: StudioJobStatus,
    platform_error: str | None,
    platform_result: dict[str, object] | None,
) -> dict[str, Any]:
    """Return an SSE event synthesized from a platform job record."""
    training_status = _training_status_from_platform_status(platform_status, platform_result)
    now = time.time()
    if training_status == "completed":
        final_metrics = (platform_result or {}).get("final_metrics")
        return {
            "data": final_metrics if isinstance(final_metrics, dict) else {},
            "event": "completed",
            "timestamp": now,
        }
    if training_status == "interrupted":
        return {
            "data": {"message": public_job_error(platform_error) or "Training interrupted."},
            "event": "interrupted",
            "timestamp": now,
        }
    if training_status == "failed":
        return {
            "data": {"message": public_job_error(platform_error) or "Training failed."},
            "event": "error",
            "timestamp": now,
        }
    if training_status == "stopped":
        return {
            "data": {"message": public_job_error(platform_error) or "Training stopped."},
            "event": "stopped",
            "timestamp": now,
        }
    # Named invariant (owner ruling 2026-12-18): the only caller passes a terminal status,
    # and every terminal status maps to completed, interrupted, failed or stopped above.
    return {"event": "heartbeat"}  # pragma: no cover - named invariant


def _json_event_payload(payload: dict[str, object]) -> dict[str, object]:
    """Return a JSON-compatible copy of a Training Monitor SSE event."""
    converted = {str(key): _json_compatible(value) for key, value in payload.items()}
    return cast(dict[str, object], converted)


def _json_compatible(value: object) -> Any:
    """Return ``value`` converted to JSON-compatible containers."""
    if value is None or isinstance(value, str | bool | int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): _json_compatible(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_json_compatible(item) for item in value]
    return str(value)


def _read_live_training_events(
    job_manager: StudioJobService,
    job_id: str,
    *,
    offset: int,
    buffer: bytes,
) -> tuple[list[dict[str, object]], int, bytes]:
    """Read the events that one slice of a worker's JSONL log completes.

    The line that the slice cuts is returned as bytes: the cut may lie within a character.
    """
    payload, new_offset = job_manager.read_live_artifact_bytes(
        job_id,
        TRAINING_EVENT_LOG_ARTIFACT_PATH,
        offset=offset,
        max_bytes=TRAINING_EVENT_LOG_SLICE_BYTES,
    )
    if not payload:
        return [], new_offset, buffer
    *lines, next_buffer = (buffer + payload).split(b"\n")
    events: list[dict[str, object]] = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        try:
            event = json.loads(stripped.decode("utf-8"))
        except ValueError:
            continue
        if isinstance(event, dict):
            copied = dict(event)
            data = copied.get("data")
            if copied.get("event") in {"error", "interrupted", "stopped"} and data != {}:
                details = data if isinstance(data, dict) else {}
                diagnostic = details.get("message")
                message = worker_job_error(
                    {
                        "failure_schema": details.get("failure_schema"),
                        "refusal_code": details.get("refusal_code"),
                    },
                    diagnostic=diagnostic if isinstance(diagnostic, str) else "",
                )
                copied["data"] = {"message": message.public_message}
            events.append(cast(dict[str, object], copied))
    return events, new_offset, next_buffer


def _owner_allowed(owner: str, *, actor: str | None, is_admin: bool = False) -> bool:
    """Return whether ``actor`` may access a training job owned by ``owner``.

    Defaults to fail-closed (``is_admin=False``): a ``None`` actor is denied
    unless ``is_admin=True`` is explicitly passed by an unauthenticated local
    facade or administrator context.
    """
    return is_admin or (actor is not None and owner == actor)


def _enqueue_bounded(target: queue.Queue[dict[str, Any]], item: dict[str, Any]) -> None:
    """Push one event into a bounded queue, dropping the oldest if full."""
    try:
        target.put_nowait(item)
    except queue.Full:
        with suppress(queue.Empty):
            target.get_nowait()
        with suppress(queue.Full):
            target.put_nowait(item)


class _TrainingEventHub:
    """Per-subscriber bounded SSE fan-out hub for one live TrainingJob."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._history: deque[dict[str, Any]] = deque(maxlen=500)
        self.subscribers: set[queue.Queue[dict[str, Any]]] = set()
        self._terminal_replayed = False

    def publish(self, legacy: queue.Queue[dict[str, Any]], payload: dict[str, Any]) -> None:
        """Broadcast ``payload`` to the legacy queue and every active subscriber."""
        _enqueue_bounded(legacy, payload)
        with self._lock:
            self._history.append(dict(payload))
            for sub in tuple(self.subscribers):
                _enqueue_bounded(sub, dict(payload))

    @contextmanager
    def subscribe(self, status: str) -> Iterator[queue.Queue[dict[str, Any]]]:
        """Yield an independent subscriber queue and remove it on exit.

        Notes
        -----
        When ``status`` is already terminal, buffered history is replayed only
        to the first late subscriber (``_terminal_replayed``); subsequent
        subscribers observe the terminal state without duplicating buffered
        epoch history.
        """
        sub: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=500)
        with self._lock:
            terminal = status in ("completed", "stopped", "failed", "interrupted")
            if not terminal or not self._terminal_replayed:
                for item in self._history:
                    _enqueue_bounded(sub, dict(item))
                if terminal and self._history:
                    self._terminal_replayed = True
            self.subscribers.add(sub)
        try:
            yield sub
        finally:
            with self._lock:
                self.subscribers.discard(sub)
