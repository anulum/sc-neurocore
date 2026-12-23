# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — An audit event and somebody else who holds the audit log

"""Hold a Studio audit log from outside, and one event to record on it."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from threading import Timer

from sc_neurocore.studio.platform.audit_log_lock import audit_lock_path
from sc_neurocore.studio.platform.policy import AuditEvent

EVENT = AuditEvent(
    action="studio.auth.login",
    route="/api/studio/auth/login",
    principal_id="operator-7",
    decision="allow",
    reason="authorized",
)


@contextmanager
def held_by_somebody_else(log: Path) -> Iterator[None]:
    """Hold the lock of a log as a process does that is writing.

    Parameters
    ----------
    log : Path
        A log that has at least one event, so that its lock is there.

    Yields
    ------
    None
        While nobody else may read or write the log.
    """
    other = sqlite3.connect(audit_lock_path(log), isolation_level=None)
    try:
        other.execute("BEGIN EXCLUSIVE")
        yield
    finally:
        other.close()


@contextmanager
def held_by_a_writer_then_by_a_reader(log: Path, seconds: float) -> Iterator[None]:
    """Hold the lock of a log alone for a while, and then together with other readers.

    The reader takes over without a gap: a row that is still being fetched keeps the shared
    lock when the writing transaction ends.

    Parameters
    ----------
    log : Path
        A log that has at least one event, so that its lock is there.
    seconds : float
        How long the writer holds it.

    Yields
    ------
    None
        While first nobody else may read or write the log, and later nobody may write it.
    """
    other = sqlite3.connect(audit_lock_path(log), isolation_level=None, check_same_thread=False)
    try:
        other.execute("BEGIN EXCLUSIVE")
        rows = other.execute("SELECT 1 FROM (VALUES (1), (2)) LEFT JOIN sqlite_master ON 1")
        rows.fetchone()
        reader = Timer(seconds, other.execute, ["COMMIT"])
        reader.start()
        yield
        reader.join()
    finally:
        other.close()
