# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Embedded job activity during process-owned scratch cleanup

"""Coordinate jobs using the same temporary directory through interpreter shutdown."""

from __future__ import annotations

import atexit
from collections.abc import Iterator
from contextlib import contextmanager
import logging
import os
from pathlib import Path
import shutil
import tempfile
import threading
import time
from weakref import WeakKeyDictionary

from sc_neurocore.studio.platform.jobs_models import StudioJobRefused


class JobActivity:
    """Track admissions and live threads that may access a manager's job root."""

    def __init__(self) -> None:
        """Keep weak thread handles so finished jobs do not accumulate."""
        self._condition = threading.Condition()
        self._submitting = 0
        self._stopping = False
        self._threads: WeakKeyDictionary[threading.Thread, threading.Event | None] = (
            WeakKeyDictionary()
        )

    @contextmanager
    def submission(self) -> Iterator[None]:
        """Hold the root from the start of admission until its supervisor is registered."""
        with self._condition:
            if self._stopping:
                raise StudioJobRefused("Studio is shutting down its scratch job workspace.")
            self._submitting += 1
        try:
            yield
        finally:
            with self._condition:
                self._submitting -= 1
                self._condition.notify_all()

    def track(self, thread: threading.Thread, stop: threading.Event | None = None) -> None:
        """Register a child before its submitting call or supervising thread can finish."""
        with self._condition:
            self._threads[thread] = stop
            if self._stopping and stop is not None:
                stop.set()

    def scratch_root(self, unreaped: set[str]) -> Path:
        """Create a process-private root and register its owner-checked exit handler."""
        root = Path(tempfile.mkdtemp(prefix="sc-neurocore-studio-jobs-"))
        atexit.register(self.remove_scratch, root, os.getpid(), unreaped)
        return root

    def remove_scratch(
        self, root: Path, owner_pid: int, unreaped: set[str], *, timeout: float = 20.0
    ) -> None:
        """Stop local jobs before removing scratch. Preserve it if a user may still be live.

        The single deadline covers admissions, supervisors, registration and task threads.
        The normal budget allows for a busy ledger and process-group termination. A fork
        inherits the handler but cannot acquire the parent's locks or remove its files.
        """
        if os.getpid() != owner_pid:
            return
        deadline = time.monotonic() + timeout
        with self._condition:
            self._stopping = True
            for stop in list(self._threads.values()):
                if stop is not None:
                    stop.set()
            submitted = self._condition.wait_for(
                lambda: self._submitting == 0, timeout=max(0.0, deadline - time.monotonic())
            )
        while submitted:
            with self._condition:
                active = [thread for thread in self._threads if thread.is_alive()]
            if not active:
                if not unreaped:
                    try:
                        shutil.rmtree(root)
                    except FileNotFoundError:
                        if root.exists():
                            raise
                    return
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            active[0].join(remaining)
        logging.getLogger(__name__).warning(
            "Retaining Studio scratch because job shutdown could not confirm all workers stopped: %s",
            root,
        )
