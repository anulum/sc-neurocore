# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio job ledger connection lifecycle

"""Ledger connections close without crashing a live thread, and none outlives its ledger."""

from __future__ import annotations

import gc
import os
import sqlite3
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform import StudioRuntimeSettings
from sc_neurocore.studio.platform.jobs import StudioJobManager
from sc_neurocore.studio.platform.jobs_ledger import StudioJobLedger
from sc_neurocore.studio.platform.storage_isolated_jobs import IsolatedJobManager
from tools.host_limits import time_limit

ROOT = Path(__file__).resolve().parents[1]

#: A child that exits while a daemon thread holds a ledger connection. Its first
#: statement registers ``after_the_ledger``; atexit handlers run last-registered
#: first, so that handler runs after the ledger's own exit handling. It then prints
#: whether each connection is closed, lets the daemon use the ledger once, and
#: prints what that use returned or raised.
EXIT_CHILD = """
import atexit
facts = {}

def after_the_ledger():
    closed = facts["closed"]
    print("held closed:", closed(facts["held"]))
    print("main closed:", closed(facts["main"]))
    print("ended closed:", closed(facts["ended"]))
    facts["go"].set()
    print("daemon:", facts["result"] if facts["done"].wait(float(sys.argv[2])) else "no answer")

atexit.register(after_the_ledger)

import sqlite3
import sys
import threading
from pathlib import Path

from sc_neurocore.studio.platform.jobs_ledger import StudioJobLedger


def closed(connection):
    try:
        connection.execute("SELECT 1")
    except sqlite3.ProgrammingError:
        return True
    return False


ledger = StudioJobLedger(root=Path(sys.argv[1]))
facts.update(closed=closed, go=threading.Event(), done=threading.Event())
ready = threading.Event()


def daemon():
    facts["held"] = ledger.connection()
    ready.set()
    facts["go"].wait()
    try:
        facts["result"] = ledger.connection().execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
    except Exception as exc:
        facts["result"] = type(exc).__name__
    facts["done"].set()


threading.Thread(target=daemon, daemon=True).start()
ready.wait(float(sys.argv[2]))
facts["main"] = ledger.connection()
ended = []
worker = threading.Thread(target=lambda: ended.append(ledger.connection()))
worker.start()
worker.join()
facts["ended"] = ended[0]
"""


@pytest.fixture(scope="module")
def exit_report(tmp_path_factory: pytest.TempPathFactory) -> subprocess.CompletedProcess[str]:
    """Run ``EXIT_CHILD`` once in a real child process and return its exit status and output."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT / "src"), env.get("PYTHONPATH")]))
    return subprocess.run(
        [
            sys.executable,
            "-c",
            EXIT_CHILD,
            str(tmp_path_factory.mktemp("ledger")),
            str(time_limit(300)),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=time_limit(1800),
        check=False,
    )


def _closed(connection: sqlite3.Connection) -> bool:
    try:
        connection.execute("SELECT 1")
    except sqlite3.ProgrammingError:
        return True
    return False


def _open_in_threads(ledger: StudioJobLedger, count: int) -> list[sqlite3.Connection]:
    """Open one ledger connection on each of ``count`` threads that then finish.

    The threads wait for each other before finishing, so no thread has ended
    while another opens its connection (which would close the ended one's).
    """
    opened: list[sqlite3.Connection] = []
    all_open = threading.Barrier(count)

    def use() -> None:
        connection = ledger.connection()
        connection.execute("SELECT COUNT(*) FROM jobs").fetchone()
        opened.append(connection)
        all_open.wait(timeout=time_limit(300))

    threads = [threading.Thread(target=use) for _ in range(count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return opened


def test_close_all_closes_the_callers_and_every_ended_threads_connection(tmp_path: Path) -> None:
    """Connections of threads that have ended close too, not only the caller's."""
    ledger = StudioJobLedger(root=tmp_path)
    connections = [ledger.connection(), *_open_in_threads(ledger, 3)]
    assert not any(_closed(connection) for connection in connections)

    ledger.close_all()

    assert all(_closed(connection) for connection in connections)
    # A later use on any thread opens a fresh connection instead of the closed one.
    assert ledger.connection().execute("SELECT 1").fetchone()[0] == 1
    assert not any(_closed(connection) for connection in _open_in_threads(ledger, 1))
    ledger.close_all()


def test_a_finished_threads_connection_closes_when_another_thread_opens_one(
    tmp_path: Path,
) -> None:
    """A thread that ended cannot close its connection; the next opener does."""
    ledger = StudioJobLedger(root=tmp_path)
    (finished,) = _open_in_threads(ledger, 1)
    assert not _closed(finished)

    _open_in_threads(ledger, 1)

    assert _closed(finished)
    ledger.close_all()


def test_close_all_retires_a_live_threads_connection_for_its_owner_to_close(
    tmp_path: Path,
) -> None:
    """A live thread may be inside a transaction, so its connection is left to it.

    Closing it from another thread would pull the connection out from under a
    running statement (an interpreter crash, not an exception).
    """
    ledger = StudioJobLedger(root=tmp_path)
    opened, reopened = threading.Event(), threading.Event()
    release = threading.Event()
    connections: list[sqlite3.Connection] = []

    def hold_then_reuse() -> None:
        connections.append(ledger.connection())
        opened.set()
        release.wait(timeout=time_limit(300))
        connections.append(ledger.connection())
        reopened.set()

    thread = threading.Thread(target=hold_then_reuse)
    thread.start()
    try:
        assert opened.wait(timeout=time_limit(300))
        ledger.close_all()
        assert not _closed(connections[0])
        release.set()
        assert reopened.wait(timeout=time_limit(300))
    finally:
        release.set()
        thread.join()
    assert connections[1] is not connections[0]
    assert _closed(connections[0])
    ledger.close_all()


def test_close_still_closes_only_the_callers_connection(tmp_path: Path) -> None:
    """The per-thread ``close`` keeps its contract; other threads stay open."""
    ledger = StudioJobLedger(root=tmp_path)
    mine = ledger.connection()
    started, release = threading.Event(), threading.Event()
    other: list[sqlite3.Connection] = []

    def hold() -> None:
        other.append(ledger.connection())
        started.set()
        release.wait(timeout=time_limit(300))

    thread = threading.Thread(target=hold)
    thread.start()
    started.wait(timeout=time_limit(300))
    ledger.close()
    try:
        assert _closed(mine)
        assert not _closed(other[0])
    finally:
        release.set()
        thread.join()
        ledger.close_all()


def test_a_collected_ledger_closes_every_connection_it_opened(tmp_path: Path) -> None:
    """Dropping a ledger without closing it still closes all of its connections."""
    ledger = StudioJobLedger(root=tmp_path)
    connections = [ledger.connection(), *_open_in_threads(ledger, 2)]

    del ledger
    gc.collect()

    assert all(_closed(connection) for connection in connections)


def test_closing_a_manager_closes_its_ledger(tmp_path: Path) -> None:
    """``StudioJobManager.close`` releases the ledger connections of every thread."""
    manager = StudioJobManager(
        root=tmp_path,
        allowed_kinds=frozenset({"analysis"}),
        default_timeout_seconds=time_limit(120),
    )
    connections = [manager._ledger.connection(), *_open_in_threads(manager._ledger, 2)]

    manager.close()
    manager.close()

    assert all(_closed(connection) for connection in connections)


def test_application_shutdown_closes_the_job_ledger(tmp_path: Path) -> None:
    """Leaving the application's lifespan closes what no live thread holds, retires the rest."""
    app = create_app(StudioRuntimeSettings(job_root_path=str(tmp_path / "jobs")))
    ledger = app.state.studio_job_manager._ledger
    with TestClient(app, base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}):
        mine = ledger.connection()
        ended = _open_in_threads(ledger, 2)
        assert not any(_closed(connection) for connection in [mine, *ended])

    assert all(_closed(connection) for connection in ended)
    # Shutdown ran on another thread; this live thread's connection was retired, not
    # closed under it, and is closed by this thread's next use of the ledger.
    assert not _closed(mine)
    assert ledger.connection() is not mine
    assert _closed(mine)
    ledger.close_all()


def test_application_shutdown_passes_by_a_manager_that_owns_no_ledger(tmp_path: Path) -> None:
    """The isolated job manager owns no ledger and has no ``close``; shutdown leaves it alone.

    In isolated mode every durable job operation goes to the storage authority,
    so the application's shutdown step finds nothing to close and must not fail.
    """
    assert not hasattr(IsolatedJobManager, "close")
    app = create_app(StudioRuntimeSettings(job_root_path=str(tmp_path / "jobs")))
    local = app.state.studio_job_manager
    app.state.studio_job_manager = object.__new__(IsolatedJobManager)
    try:
        with TestClient(app, base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}):
            pass
    finally:
        local.close()


def test_interpreter_exit_leaves_a_live_threads_connection_to_it(
    exit_report: subprocess.CompletedProcess[str],
) -> None:
    """A daemon thread that still uses the ledger at exit is not handed a closed connection.

    A process-job supervisor is such a thread: a process that exits with a job
    running leaves it supervising. Closing its connection at exit made its next
    ledger write raise ``sqlite3.ProgrammingError`` in the thread.
    """
    lines = exit_report.stdout.splitlines()
    assert exit_report.returncode == 0, exit_report.stderr
    assert "held closed: False" in lines
    assert "daemon: 0" in lines
    assert "Exception in thread" not in exit_report.stderr


def test_interpreter_exit_closes_the_exiting_and_ended_threads_connections(
    exit_report: subprocess.CompletedProcess[str],
) -> None:
    """At exit the connections no live thread can be using are still closed."""
    lines = exit_report.stdout.splitlines()
    assert exit_report.returncode == 0, exit_report.stderr
    assert "main closed: True" in lines
    assert "ended closed: True" in lines


def test_worker_retries_ledger_renewal_after_storage_returns(tmp_path: Path) -> None:
    """An unavailable root refuses reads and the original worker recovers the saved job."""
    root = tmp_path / "jobs"
    preserved = tmp_path / "offline"
    ledger = StudioJobLedger(root=root)
    job = ledger.create(
        job_id="sj_0000000000000001",
        kind="training",
        actor="operator",
        workspace="local",
        request_id=None,
        idempotency_key=None,
        experiment_sha256=None,
        admission=None,
        execution_model="process",
    ).record
    with ThreadPoolExecutor(max_workers=1) as worker:
        assert worker.submit(ledger.record, job.job_id).result() == job
        previous = worker.submit(ledger.connection).result()
        ledger.close_all()
        root.rename(preserved)
        try:
            with pytest.raises(sqlite3.OperationalError):
                worker.submit(ledger.record, job.job_id).result()
            with pytest.raises(sqlite3.OperationalError):
                worker.submit(ledger.record, job.job_id).result()
            assert worker.submit(lambda: previous.in_transaction).result() is False
        finally:
            preserved.rename(root)
        assert worker.submit(ledger.record, job.job_id).result() == job
        assert ledger.record(job.job_id) == job
    ledger.close_all()


def test_explicitly_closed_borrowed_handle_recovers_and_transactions_survive_retirement(
    tmp_path: Path,
) -> None:
    """Refresh a caller-closed handle and keep a retired active transaction usable to commit."""
    ledger = StudioJobLedger(root=tmp_path)
    connection = ledger.connection()
    connection.close()
    with ledger.transaction() as active:
        active.execute("CREATE TABLE observed (value INTEGER)")
        with ThreadPoolExecutor(max_workers=1) as worker:
            worker.submit(ledger.close_all).result()
        assert ledger.connection() is active
        active.execute("INSERT INTO observed VALUES (7)")
    refreshed = ledger.connection()
    assert refreshed is not active
    assert refreshed.execute("SELECT value FROM observed").fetchone()[0] == 7
    ledger.close_all()


def test_failed_ledger_configuration_releases_its_database_file(tmp_path: Path) -> None:
    """Even a retained setup exception holds no descriptor on a rejected database file."""
    root = tmp_path / "jobs"
    ledger = StudioJobLedger(root=root)
    ledger.close()
    path = ledger.path
    preserved = tmp_path / "valid-database"
    path.rename(preserved)
    try:
        path.write_bytes(b"invalid sqlite file" * 64)
        with pytest.raises(sqlite3.DatabaseError, match="not a database") as failed:
            ledger.connection()
        assert failed.value.__traceback__ is not None
        # A retained traceback still owns the connection object. SQLite must have
        # already released the descriptor, independently of garbage collection.
        descriptor_dir = Path("/proc/self/fd")
        if descriptor_dir.is_dir():
            assert path not in {fd.resolve() for fd in descriptor_dir.iterdir()}
    finally:
        preserved.replace(path)
    assert ledger.list_records() == ()
    ledger.close_all()
