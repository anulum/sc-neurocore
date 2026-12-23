# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — One writer at a time on a Studio audit log

"""Keep the processes that share one audit log apart.

Each audit row names the hash of the row before it, so nobody may append between the reading
of the last row and the writing of the next. A second Studio process on the same log would do
exactly that.

The hold is a transaction on an empty SQLite file, the same portable locking that keeps an
identity store with one process. It ends with the process, however that ends. The file lies in
a folder beside the log that only the account of the log may enter: a shared hold needs no
more than read access, so any account that could open the file could stop every writer.
"""

from __future__ import annotations

import os
import sqlite3
import stat
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


class AuditLogBusy(OSError):
    """Others kept the audit log for longer than the caller waits."""


class AuditLogLockUnavailable(OSError):
    """The lock beside the audit log cannot be opened, or not for writing."""


def audit_lock_path(log: Path) -> Path:
    """Return the file that stands for the audit log while it is held.

    Parameters
    ----------
    log : Path
        The active audit log.

    Returns
    -------
    Path
        The lock file, alone in a folder beside the log.
    """
    return log.with_name(f"{log.name}.lock") / "writer"


@contextmanager
def writing_audit_log(log: Path, timeout_seconds: float) -> Iterator[None]:
    """Hold the audit log alone, against writers and readers of every process.

    When others hold it for the whole time, the wait ends with ``AuditLogBusy``.

    Parameters
    ----------
    log : Path
        The active audit log; its directory has to exist.
    timeout_seconds : float
        How long to wait for others.

    Yields
    ------
    None
        While the log is held.

    Raises
    ------
    AuditLogLockUnavailable
        When the lock cannot be created or written, or belongs to another account.
    """
    lock = audit_lock_path(log)
    try:
        lock.parent.mkdir(mode=0o700, exist_ok=True)
        if stat.S_IMODE(lock.parent.stat().st_mode) & 0o077:
            lock.parent.chmod(0o700)
    except OSError as error:
        raise AuditLogLockUnavailable("the audit lock cannot be opened") from error
    with _transaction(str(lock), "BEGIN EXCLUSIVE", timeout_seconds, uri=False):
        # on a file that is read-only for this account, SQLite begins without a lock
        if not os.access(lock, os.W_OK):
            raise AuditLogLockUnavailable("the audit lock is read-only")
        yield


@contextmanager
def reading_audit_log(log: Path, timeout_seconds: float) -> Iterator[None]:
    """Hold the audit log against writers, together with other readers.

    Nothing is created. A log without a lock was never written under one, for example a copy
    in an archive, and is read as it is. When a writer holds the log for the whole time, the
    wait ends with ``AuditLogBusy``.

    Parameters
    ----------
    log : Path
        The active audit log.
    timeout_seconds : float
        How long to wait for a writer.

    Yields
    ------
    None
        While no process writes.

    Raises
    ------
    AuditLogLockUnavailable
        When the lock is there but cannot be read, for example by another account.
    """
    lock = audit_lock_path(log)
    try:
        lock.stat()
        written_under_a_lock = True
    except FileNotFoundError:
        written_under_a_lock = False
    except OSError as error:
        raise AuditLogLockUnavailable("the audit lock cannot be opened") from error
    if not written_under_a_lock:
        yield
        return
    address = f"{lock.absolute().as_uri()}?mode=ro"
    with _transaction(address, "BEGIN", timeout_seconds, uri=True):
        yield


@contextmanager
def _transaction(target: str, begin: str, timeout_seconds: float, *, uri: bool) -> Iterator[None]:
    """Keep one transaction on the lock file open while the caller works."""
    deadline = time.monotonic() + timeout_seconds
    try:
        connection = sqlite3.connect(target, isolation_level=None, uri=uri)
    except sqlite3.Error as error:
        raise AuditLogLockUnavailable("the audit lock cannot be opened") from error
    try:
        try:
            for statement in (
                # without a journal beside it; the lock file never holds a row
                "PRAGMA journal_mode=MEMORY",
                begin,
                # a plain BEGIN takes its shared lock with the first look at the file
                "SELECT count(*) FROM sqlite_master",
            ):
                # each statement can meet others, and SQLite would let each wait for the whole time
                left = max(0.0, deadline - time.monotonic())
                connection.execute(f"PRAGMA busy_timeout={round(left * 1000)}")
                connection.execute(statement).fetchone()
        except sqlite3.Error as error:
            if error.sqlite_errorcode == sqlite3.SQLITE_BUSY:
                raise AuditLogBusy("the audit log is in use") from error
            raise AuditLogLockUnavailable("the audit lock cannot be opened") from error
        yield
    finally:
        connection.close()


__all__ = [
    "AuditLogBusy",
    "AuditLogLockUnavailable",
    "audit_lock_path",
    "reading_audit_log",
    "writing_audit_log",
]
