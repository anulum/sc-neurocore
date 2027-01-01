# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — One writer at a time per Studio workspace

"""One writer at a time per workspace, across threads and across processes.

An append-only revision store refuses a stale save only if reading the head
and writing the next revision happen together. They did not: two savers read
the same head, both believed they were creating revision 1, and both were
acknowledged while one payload was overwritten. A check that another writer
can walk through is not a check.

The exclusion is a SQLite ``BEGIN IMMEDIATE`` on a small database of its own,
one per workspace, which is the same primitive the job ledger already relies
on for single-host serialisation:

* it is enforced by the operating system, so **separate processes** sharing
  one project root exclude each other, not only threads of one server;
* it is released when the connection closes **and when the process dies**, so
  a crashed or killed worker cannot leave a workspace permanently locked;
* the wait is **bounded**: a writer that cannot take the lock within the
  timeout is refused with :class:`WorkspaceLockTimeout` rather than blocking
  a request thread indefinitely.

The lock database lives beside the workspaces rather than inside one, because
deleting a workspace moves its directory into the trash: a lock kept inside
would vanish underneath the writer holding it, and restoring would bring back
a stale one.

Within one process the lock is re-entrant per thread, so a locked operation
may call another one — a save reads the head, a restore checks for a live
workspace — without deadlocking against itself. A different thread still
waits, and so does a different process.

Limitation, stated rather than implied: this serialises writers that share a
filesystem which implements SQLite's locking. Two hosts over one network
share are outside what it can promise, exactly as for the job ledger.
"""

from __future__ import annotations

import os
import sqlite3
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

#: Directory under the project root holding one lock database per workspace.
LOCK_DIR = ".locks"
#: Suffix of one workspace's lock database.
LOCK_SUFFIX = ".lock.sqlite3"
#: How long a writer waits for another writer before being refused, in seconds.
DEFAULT_LOCK_TIMEOUT = 10.0


class WorkspaceLockTimeout(TimeoutError):
    """Raised when another writer held a workspace for longer than the wait.

    Parameters
    ----------
    name : str
        Name of the workspace.
    timeout : float
        Number of seconds that were waited.

    Attributes
    ----------
    name : str
        The workspace that was busy.
    timeout : float
        The configured wait for the complete lock acquisition, in seconds.
    """

    def __init__(self, *, name: str, timeout: float) -> None:
        super().__init__(
            f"another writer held workspace {name!r} for longer than {timeout} seconds; "
            "nothing was written, so the same save can be retried."
        )
        self.name = name
        self.timeout = timeout

    def to_public_detail(self) -> dict[str, object]:
        """Return the path-free public error detail."""
        return {
            "error": "workspace_busy",
            "name": self.name,
            "reason": str(self),
            "timeout_seconds": self.timeout,
        }


class WorkspaceLockUnavailable(OSError):
    """Raised when the lock of a workspace cannot be taken, although nobody holds it.

    The disk may be full, or the lock file or its folder may belong to another account.
    Waiting and trying again does not help before that is repaired.

    Parameters
    ----------
    name : str
        The workspace whose lock cannot be written.
    """

    def __init__(self, name: str) -> None:
        super().__init__(
            f"the lock of workspace {name!r} cannot be written. Nothing was changed. Check that "
            "the disk of the project folder has room and that Studio's account may write there."
        )
        self.name = name

    def to_public_detail(self) -> dict[str, object]:
        """Return the path-free public error detail."""
        return {
            "error": "workspace_lock_unavailable",
            "name": self.name,
            "reason": str(self),
        }


#: Answers of SQLite that say that somebody else holds the lock.
_HELD = (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)

#: Maximum number of characters accepted for a single workspace name.
MAX_WORKSPACE_NAME_LENGTH = 128
#: Longest name that the usual file systems give one file or folder, in bytes.
MAX_FILE_NAME_BYTES = 255
#: Maximum number of bytes: SQLite keeps a journal beside the lock, whose name has to fit too.
MAX_WORKSPACE_NAME_BYTES = MAX_FILE_NAME_BYTES - len(f"{LOCK_SUFFIX}-journal")


def name_fits(name: str) -> bool:
    """Tell whether every file that the store names after a workspace can have its name.

    Parameters
    ----------
    name : str
        Workspace name.

    Returns
    -------
    bool
        Whether the name keeps to :data:`MAX_WORKSPACE_NAME_LENGTH` characters and
        :data:`MAX_WORKSPACE_NAME_BYTES` bytes. A letter outside ASCII takes two to four bytes.
    """
    return (
        len(name) <= MAX_WORKSPACE_NAME_LENGTH
        and len(os.fsencode(name)) <= MAX_WORKSPACE_NAME_BYTES
    )


def entry_path(root: Path, entry: str) -> Path:
    """Return the path of one direct entry of a folder, and of nothing else.

    The names of workspaces are checked where they arrive. Every path that is made of one is
    checked here again, so a caller that forgot the first check cannot leave the folder.

    Parameters
    ----------
    root : Path
        The folder.
    entry : str
        Name of a file or folder in it.

    Returns
    -------
    Path
        The absolute path, without a look at the disk. It is that of a link and not of its target.

    Raises
    ------
    ValueError
        The name is empty, leads out of the folder or into one of its folders.
    """
    folder = os.path.abspath(root)
    path = os.path.normpath(os.path.join(folder, entry))
    if not path.startswith(os.path.join(folder, "")) or os.path.dirname(path) != folder:
        raise ValueError("Invalid workspace name")
    return Path(path)


def lock_path(root: Path, name: str) -> Path:
    """Return the lock database of one workspace under a project root.

    Parameters
    ----------
    root : Path
        The project root holding the workspaces.
    name : str
        Workspace name, one non-hidden path segment.

    Returns
    -------
    Path
        Its path.

    Raises
    ------
    ValueError
        The name is empty, starts with a dot (including ``.locks`` and
        ``.trash``), contains separators or control characters, or is longer
        than :func:`name_fits` allows.
    """
    if (
        not isinstance(name, str)
        or not name.strip()
        or not name_fits(name)
        or name.startswith(".")
        or name.strip().startswith(".")
        or "/" in name
        or "\\" in name
        or ":" in name
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in name)
    ):
        raise ValueError("Invalid workspace name")
    return entry_path(root / LOCK_DIR, f"{name}{LOCK_SUFFIX}")


@dataclass
class _Holding:
    """One workspace's lock as this process holds it.

    ``depth`` counts the nested acquisitions of the thread that holds
    ``guard``, so only the outermost one opens and closes the database
    connection that excludes the other processes. ``waiters`` tracks active
    and waiting callers so the registry evicts idle entries deterministically.
    """

    guard: threading.RLock = field(default_factory=threading.RLock)
    depth: int = 0
    waiters: int = 0


_REGISTRY_GUARD = threading.Lock()
_REGISTRY: dict[str, _Holding] = {}


def _acquire_holding(path: Path) -> tuple[str, _Holding]:
    """Return and pin this process's record for one lock database."""
    key = str(path)
    with _REGISTRY_GUARD:
        holding = _REGISTRY.get(key)
        if holding is None:
            holding = _Holding()
            _REGISTRY[key] = holding
        holding.waiters += 1
        return key, holding


def _release_holding(key: str, holding: _Holding) -> None:
    """Decrement active waiters and evict the entry once idle."""
    with _REGISTRY_GUARD:
        holding.waiters -= 1
        if holding.waiters <= 0 and holding.depth == 0:
            _REGISTRY.pop(key, None)


def _connect(path: Path, name: str, *, timeout: float, started: float) -> sqlite3.Connection:
    """Give SQLite the remaining wait and tell a lock that is held from one that cannot be made."""
    remaining = timeout - (time.monotonic() - started)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(path, timeout=max(remaining, 0.0), isolation_level=None)
    except (OSError, sqlite3.OperationalError) as exc:
        raise WorkspaceLockUnavailable(name) from exc
    try:
        connection.execute("BEGIN IMMEDIATE")
    except sqlite3.OperationalError as exc:
        connection.close()
        # The low byte is the primary code; the rest of the number tells the variant.
        if exc.sqlite_errorcode & 0xFF in _HELD:
            raise WorkspaceLockTimeout(name=name, timeout=timeout) from exc
        raise WorkspaceLockUnavailable(name) from exc
    except BaseException:
        connection.close()
        raise
    return connection


@contextmanager
def workspace_lock(
    root: Path, name: str, *, timeout: float = DEFAULT_LOCK_TIMEOUT
) -> Iterator[None]:
    """Hold one workspace against every other writer for the block's duration.

    Parameters
    ----------
    root : Path
        The project root holding the workspaces.
    name : str
        Workspace name.
    timeout : float, default=DEFAULT_LOCK_TIMEOUT
        How long to wait for another writer before refusing.

    Yields
    ------
    None
        The block runs with the workspace held.

    Raises
    ------
    WorkspaceLockTimeout
        Another thread or process held the workspace for the whole wait.
        Nothing was written.
    BaseException
        On any other failure, after the lock was given back.

    Notes
    -----
    A called function raises ``WorkspaceLockUnavailable``: the lock cannot be written, on a full
    disk for example. Nothing was written.

    A called function raises ``ValueError``: the name is not a single path segment.
    """
    path = lock_path(root, name)
    key, holding = _acquire_holding(path)
    try:
        started = time.monotonic()
        if not holding.guard.acquire(timeout=max(timeout, 0.0)):
            raise WorkspaceLockTimeout(name=name, timeout=timeout)
        opened: sqlite3.Connection | None = None
        try:
            if holding.depth == 0:
                opened = _connect(path, name, timeout=timeout, started=started)
            holding.depth += 1
        except BaseException:
            holding.guard.release()
            raise
        try:
            yield
        finally:
            holding.depth -= 1
            if opened is not None:
                # Only the outermost acquisition closes it. Closing rolls the
                # transaction back and releases the write lock, whether the block
                # returned or raised.
                opened.close()
            holding.guard.release()
    finally:
        _release_holding(key, holding)


__all__ = [
    "DEFAULT_LOCK_TIMEOUT",
    "LOCK_DIR",
    "LOCK_SUFFIX",
    "WorkspaceLockTimeout",
    "WorkspaceLockUnavailable",
    "entry_path",
    "lock_path",
    "workspace_lock",
]
