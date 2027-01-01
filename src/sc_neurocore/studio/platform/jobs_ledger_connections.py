# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio job ledger connection registry

"""Every sqlite connection a job ledger opens, so that all of them can be closed.

The ledger gives each thread its own connection. Before this registry, closing
the ledger closed only the calling thread's connection; the others were freed
by their finalizers at an unpredictable later point, which on Python 3.13 and
later raises ``ResourceWarning: unclosed database`` in whatever code happens to
run then.
"""

from __future__ import annotations

import atexit
from contextlib import ExitStack
import sqlite3
import threading
import weakref
from pathlib import Path

#: How long a ledger connection waits for a database lock, in milliseconds. A writer that
#: finds the lock held keeps retrying for this long before its statement fails.
DEFAULT_BUSY_TIMEOUT_MS = 10_000

#: Every registry whose owner is still alive, for the exit handler below.
_LIVE_REGISTRIES: weakref.WeakSet[LedgerConnectionRegistry] = weakref.WeakSet()


def _close_at_exit() -> None:
    """At interpreter exit, close what no live thread can be using; leave the rest open.

    A daemon thread can still be running then and using its connection: a
    process-job supervisor of a Studio that exits with a job running is one.
    Its connection is retired, as :meth:`LedgerConnectionRegistry.close_all`
    does, and the process's end releases it.
    """
    for registry in list(_LIVE_REGISTRIES):
        registry.close_all()


atexit.register(_close_at_exit)


class LedgerConnectionRegistry:
    """Thread-owned ledger connections, each closed only when nothing can still use it.

    Each connection is used only by the thread that opened it. A connection is
    closed by its own thread, or by another thread only once its owner has
    ended; a live thread may be inside a transaction, and closing its
    connection under it would crash the interpreter. Connections are created
    with ``check_same_thread=False`` only so that an ended thread's connection
    can be closed from another thread.

    Parameters
    ----------
    owner : object
        The object whose end closes the connections.

    Notes
    -----
    At interpreter exit ``owner`` may still be alive and in use by a daemon thread, so the finalizer
    does not run then; the module's exit handler closes only the connections no live thread can be
    using.
    """

    def __init__(self, *, owner: object) -> None:
        self._lock = threading.Lock()
        self._connections: list[tuple[threading.Thread, sqlite3.Connection]] = []
        self._generation = 0
        # The callback holds this registry, never the owner, so it cannot keep the owner alive.
        # Once the owner is unreachable no thread can be using its connections.
        weakref.finalize(owner, self._close_every).atexit = False
        _LIVE_REGISTRIES.add(self)

    def current(
        self, entry: tuple[int, sqlite3.Connection] | None, path: Path, busy_timeout_ms: int
    ) -> tuple[int, sqlite3.Connection]:
        """Return the calling thread's ``(generation, connection)``, opening it if needed.

        ``entry`` is what the caller cached. A connection retired by
        :meth:`close_all` is replaced here, by its own thread; while it is still
        inside a transaction it is kept, because closing it would abort that
        transaction. It is replaced on the first use after the transaction ends.
        """
        if entry is not None:
            try:
                active_transaction = entry[1].in_transaction
            except sqlite3.ProgrammingError:
                # The thread can close the handle returned by ledger.connection().
                pass
            else:
                if entry[0] == self._generation or active_transaction:
                    return entry
        retired = None if entry is None else entry[1]
        return self._generation, self.open(path, busy_timeout_ms, retired)

    def open(
        self, path: Path, busy_timeout_ms: int, retired: sqlite3.Connection | None = None
    ) -> sqlite3.Connection:
        """Open a ledger connection for the calling thread and record it.

        The connection runs in autocommit mode (transactions are explicit), in
        WAL journal mode with full synchronous writes, and waits up to
        ``busy_timeout_ms`` for a lock. ``retired`` is the caller's own
        connection from an earlier generation. Keep it retryable until the
        replacement is configured. Also close connections of threads that ended.
        """
        connection = sqlite3.connect(
            path,
            timeout=busy_timeout_ms / 1000.0,
            isolation_level=None,
            check_same_thread=False,
        )
        with ExitStack() as unregistered:
            unregistered.callback(connection.close)
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA synchronous=FULL")
            connection.execute(f"PRAGMA busy_timeout={busy_timeout_ms}")
            with self._lock:
                stale = self._take_closable()
                self._connections.append((threading.current_thread(), connection))
            unregistered.pop_all()
        if retired is not None:
            self.forget(retired)
        for old in stale:
            old.close()
        return connection

    def _take_closable(self, caller: threading.Thread | None = None) -> list[sqlite3.Connection]:
        """Partition connections under the registry lock using one liveness check per owner."""
        closing = []
        retained = []
        for owner, connection in self._connections:
            if owner is caller or not owner.is_alive():
                closing.append(connection)
            else:
                retained.append((owner, connection))
        self._connections = retained
        return closing

    def forget(self, connection: sqlite3.Connection) -> None:
        """Close ``connection`` and stop tracking it."""
        with self._lock:
            self._connections = [(t, c) for t, c in self._connections if c is not connection]
        connection.close()

    def close_all(self) -> None:
        """Close the caller's and every ended thread's connection; retire the rest.

        A connection of another live thread is left open, because that thread
        may be using it right now. It belongs to an earlier generation from here
        on, so its owner closes it on its next use of the ledger.
        """
        me = threading.current_thread()
        with self._lock:
            self._generation += 1
            closable = self._take_closable(me)
        for connection in closable:
            connection.close()

    def _close_every(self) -> None:
        with self._lock:
            connections = [c for _, c in self._connections]
            self._connections = []
        for connection in connections:
            connection.close()
