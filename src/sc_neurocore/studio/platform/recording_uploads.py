# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Custody of staged Studio recordings

"""Own bounded, actor-scoped uploads using private, unlinked files."""

from __future__ import annotations

import hashlib
import secrets
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryFile
from threading import Lock, Timer

from sc_neurocore.studio.platform.recording_limits import (
    RECORDING_CHUNK_BYTES,
    RECORDING_SUFFIX,
    RecordingLimits,
)
from sc_neurocore.studio.platform.recording_upload_state import (
    RecordingConflict,
    RecordingDeclaration,
    RecordingQuota,
    RecordingUpload,
    StagedRecording,
)
from sc_neurocore.studio.platform.storage_seed_files import ReceivedStorageSeedFile

_NO_PROGRESS = "recording upload write did not progress"


class RecordingUploads:
    """Apply the same staging contract in embedded and isolated Studio.

    Parameters
    ----------
    directory : Path
        Folder of the uploads.
    limits : RecordingLimits
        Largest sizes and ages.
    is_pending_job : Callable[[str], bool] | None, default=None
        Tells whether a job still waits for its recording.
    """

    def __init__(
        self,
        directory: Path,
        limits: RecordingLimits,
        *,
        is_pending_job: Callable[[str], bool] | None = None,
    ) -> None:
        self._directory = directory
        self.limits = limits
        self._is_pending_job = is_pending_job
        self._lock = Lock()
        self._uploads: dict[str, StagedRecording] = {}
        self._pinned: dict[str, str] = {}
        self._timer: Timer | None = None
        self._closed = False

    def open(self, actor: str, declaration: RecordingDeclaration) -> RecordingUpload:
        """Reserve the declared file length and start a private upload."""
        with self._lock:
            if self._closed:
                raise RuntimeError("recording authority is closed")
            self._expire()
            if not actor:
                raise ValueError("recording actor is required")
            self._check_quota(actor, declaration)
            upload_id = secrets.token_hex(24)
            with ExitStack() as pending:
                stream = pending.enter_context(
                    TemporaryFile("w+b", buffering=0, dir=self._directory)
                )
                staged = StagedRecording(
                    actor,
                    declaration,
                    stream,
                    expires_at=time.monotonic() + self.limits.ttl_seconds,
                )
                receipt = staged.receipt(upload_id)
                self._uploads[upload_id] = staged
                pending.callback(self._uploads.pop, upload_id)
                if self._timer is None:
                    self._arm_expiry()
                # The staging authority now owns the file until discard or expiry.
                pending.pop_all()
                return receipt

    def append(self, actor: str, upload_id: str, offset: int, chunk: bytes) -> RecordingUpload:
        """Accept the next chunk or an exact repeat of committed bytes."""
        if type(offset) is not int or offset < 0:
            raise ValueError("recording chunk offset must be a nonnegative integer")
        if not 0 < len(chunk) <= RECORDING_CHUNK_BYTES:
            raise RecordingQuota("recording chunk exceeds its byte bounds")
        with self._lock:
            staged = self._owned(actor, upload_id)
            end = offset + len(chunk)
            if staged.borrowed:
                raise RecordingConflict("recording upload is in use")
            if end <= staged.offset:
                staged.stream.seek(offset)
                if staged.stream.read(len(chunk)) != chunk:
                    raise RecordingConflict("recording chunk does not match committed bytes")
                return staged.receipt(upload_id)
            if staged.sealed or offset != staged.offset or end > staged.declaration.size:
                raise RecordingConflict("recording chunk is outside the next declared range")
            staged.stream.seek(offset)
            try:
                view = memoryview(chunk)
                while view:
                    written = staged.stream.write(view)
                    if written is None or written <= 0:
                        # Named invariant (owner ruling 2026-12-16)
                        # The blocking local staging file accepts at least one byte
                        # of a nonempty write or raises. Keep the guard so a stalled
                        # filesystem cannot spin the writer indefinitely.
                        raise OSError(_NO_PROGRESS)  # pragma: no cover - named invariant
                    view = view[written:]
            except OSError:
                try:
                    staged.stream.truncate(offset)
                except OSError:
                    self._remove(upload_id)
                raise
            staged.offset = end
            return staged.receipt(upload_id)

    def seal(self, actor: str, upload_id: str) -> RecordingUpload:
        """Validate the full declared length and digest before exposing a seed."""
        with self._lock:
            staged = self._owned(actor, upload_id)
            if not staged.sealed:
                if staged.offset != staged.declaration.size:
                    raise RecordingConflict("recording length does not match its declaration")
                staged.stream.seek(0)
                digest = hashlib.sha256()
                while chunk := staged.stream.read(RECORDING_CHUNK_BYTES):
                    digest.update(chunk)
                if digest.hexdigest() != staged.declaration.sha256:
                    self._remove(upload_id)
                    raise RecordingConflict("recording digest does not match its declaration")
                staged.sealed = True
            return staged.receipt(upload_id)

    def discard(self, actor: str, upload_id: str) -> None:
        """Release the upload unless an admitted job still needs its bytes."""
        with self._lock:
            staged = self._owned(actor, upload_id)
            if staged.borrowed:
                raise RecordingConflict("recording upload is in use")
            staged.visible = False
            self._reclaim_released(upload_id, staged)

    def pin(self, actor: str, upload_id: str, job_id: str) -> None:
        """Transfer a verified admission borrow to a specific pending job."""
        with self._lock:
            staged = self._owned(actor, upload_id, allow_hidden=True)
            previous = self._pinned.get(job_id)
            if (
                self._is_pending_job is None
                or not staged.borrowed
                or not staged.sealed
                or (previous is not None and previous != upload_id)
            ):
                raise RecordingConflict("recording job seed does not match its admission")
            self._pinned[job_id] = upload_id

    def unpin(self, job_id: str) -> None:
        """Release the worker's reference after transferring the complete input."""
        with self._lock:
            upload_id = self._pinned.pop(job_id, None)
            if upload_id is not None:
                self._reclaim_released(upload_id, self._uploads[upload_id])

    @contextmanager
    def borrow_job_seed(
        self, actor: str, job_id: str, declaration: RecordingDeclaration
    ) -> Iterator[ReceivedStorageSeedFile]:
        """Lend only the sealed input from an exact admitted recording job."""
        with self._lock:
            upload_id = self._pinned.get(job_id)
        if upload_id is None:
            raise KeyError("recording job seed not found")
        with self.borrow_seed(actor, upload_id, declaration, pinned_job=job_id) as seed:
            yield seed

    @contextmanager
    def borrow_seed(
        self,
        actor: str,
        upload_id: str,
        declaration: RecordingDeclaration,
        *,
        pinned_job: str | None = None,
    ) -> Iterator[ReceivedStorageSeedFile]:
        """Lend a sealed source to job admission until the source is copied."""
        with self._lock:
            if pinned_job is not None and self._pinned.get(pinned_job) != upload_id:
                raise KeyError("recording job seed not found")
            staged = self._owned(actor, upload_id, allow_hidden=pinned_job is not None)
            if not staged.sealed or staged.declaration != declaration or staged.borrowed:
                raise RecordingConflict("recording seed does not match an available sealed upload")
            staged.stream.seek(0)
            staged.borrowed = True
        try:
            yield ReceivedStorageSeedFile(
                f"recording{RECORDING_SUFFIX[declaration.kind]}",
                staged.stream,
                declaration.size,
                declaration.sha256,
            )
        finally:
            with self._lock:
                staged.borrowed = False
                self._reclaim_released(upload_id, staged)

    def close(self) -> None:
        """Release every upload; active admissions release their own borrow."""
        with self._lock:
            self._closed = True
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
            for upload_id, staged in tuple(self._uploads.items()):
                if not staged.borrowed:
                    self._remove(upload_id)

    def _check_quota(self, actor: str, declaration: RecordingDeclaration) -> None:
        """Apply both actor and service limits to the entire declared size."""
        owned = [item for item in self._uploads.values() if item.actor == actor]
        if (
            declaration.size > self.limits.max_bytes
            or len(owned) >= self.limits.actor_uploads
            or len(self._uploads) >= self.limits.total_uploads
            or sum(item.declaration.size for item in owned) + declaration.size
            > self.limits.actor_quota_bytes
            or sum(item.declaration.size for item in self._uploads.values()) + declaration.size
            > self.limits.total_quota_bytes
        ):
            raise RecordingQuota("recording upload quota exhausted")

    def _owned(self, actor: str, upload_id: str, *, allow_hidden: bool = False) -> StagedRecording:
        """Require actor ownership and, for browser requests, a live capability."""
        staged = self._uploads.get(upload_id)
        if self._closed or staged is None or staged.actor != actor:
            raise KeyError("recording upload not found")
        if not allow_hidden and (not staged.visible or staged.expires_at <= time.monotonic()):
            raise KeyError("recording upload not found")
        return staged

    def _reclaim_released(self, upload_id: str, staged: StagedRecording) -> None:
        """Close inactive files with no pin when their capability is gone."""
        if staged.borrowed:
            return
        if self._closed or (
            upload_id not in self._pinned.values()
            and (not staged.visible or staged.expires_at <= time.monotonic())
        ):
            self._remove(upload_id)

    def _remove(self, upload_id: str) -> None:
        """Release a reservation and its only open file handle."""
        for job_id, pinned in tuple(self._pinned.items()):
            if pinned == upload_id:
                del self._pinned[job_id]
        self._uploads.pop(upload_id).stream.close()

    def _expire(self) -> None:
        """Release expired uploads and pins no longer needed by their jobs."""
        now = time.monotonic()
        is_pending = self._is_pending_job
        if is_pending is not None:
            for job_id, upload_id in tuple(self._pinned.items()):
                staged = self._uploads[upload_id]
                if (not staged.visible or staged.expires_at <= now) and not is_pending(job_id):
                    del self._pinned[job_id]
        for upload_id, staged in tuple(self._uploads.items()):
            self._reclaim_released(upload_id, staged)

    def _arm_expiry(self) -> None:
        """Schedule capability expiry and recheck pins left by idle supervisors."""
        now = time.monotonic()
        pinned = set(self._pinned.values())
        deadlines = [
            staged.expires_at
            for upload_id, staged in self._uploads.items()
            if staged.expires_at > now or (not staged.borrowed and upload_id not in pinned)
        ]
        if pinned:
            deadlines.append(now + self.limits.ttl_seconds)
        if deadlines:
            timer = Timer(max(0.0, min(deadlines) - now), self._timer_expire)
            timer.daemon = True
            timer.start()
            self._timer = timer

    def _timer_expire(self) -> None:
        """Run expiry even if the browser has disconnected."""
        with self._lock:
            self._timer = None
            if not self._closed:
                self._expire()
                self._arm_expiry()
