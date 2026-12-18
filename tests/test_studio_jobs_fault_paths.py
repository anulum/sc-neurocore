# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio job custody when the operating system does not cooperate

"""Exercise Studio job fault paths through real workers, ledgers, and directories.

Host-wide failures such as refused thread creation or an unreaped process group
need a controlled boundary injection. Purge races instead create real conflicting
filesystem entries at the point where the job manager observes them.
"""

from __future__ import annotations

import ctypes
import errno
import os
import signal
import socket
import sqlite3
import subprocess
import sys
import threading
import time
import types
from pathlib import Path
from typing import Any

import pytest

from sc_neurocore.studio.platform import (
    jobs_ledger_supervisor,
    jobs_manager_thread,
    jobs_process_protocol,
    jobs_process_state,
    jobs_purge_paths,
    jobs_purge_recovery,
    jobs_reaper,
    jobs_worker_recovery,
)
from sc_neurocore.studio.platform.jobs import StudioJobContext, StudioJobManager
from sc_neurocore.studio.platform.jobs_ledger_supervisor import (
    supervisor_is_alive,
)
from sc_neurocore.studio.platform.jobs_models import StudioJobRejected
from sc_neurocore.studio.platform.jobs_reaper import ReapReport, reap_process_group
from tests.studio_seccomp_support import Refusal, run_refused
from tests.studio_reduced_interpreter import run_in_reduced_interpreter

#: A process id no live process holds on this host during the test.
ABSENT_PID = 4_194_000


def _absent_pid() -> int:
    assert not Path(f"/proc/{ABSENT_PID}").exists()
    return ABSENT_PID


class RefusedThread(threading.Thread):
    """A thread the interpreter refuses to start, as it does at its thread limit."""

    def start(self) -> None:
        """Refuse thread creation before any worker can execute."""
        raise RuntimeError("can't start new thread")


class StartedThenRefusedThread(threading.Thread):
    """A thread that starts and whose start still reports an error."""

    def start(self) -> None:
        """Start the real thread before reporting a creation failure."""
        super().start()
        raise RuntimeError("thread start reported an error after starting")


def _threading_with(thread_class: type[threading.Thread]) -> types.SimpleNamespace:
    return types.SimpleNamespace(Thread=thread_class, Event=threading.Event)


def _manager(root: Path, **options: Any) -> StudioJobManager:
    return StudioJobManager(
        root=root,
        allowed_kinds=frozenset({"analysis", "compiler"}),
        default_timeout_seconds=options.pop("timeout", 15.0),
        **options,
    )


# A fresh interpreter lowers its own process limit to zero, so the kernel
# refuses the next thread it is asked to start.
_SUBMIT_AT_THE_THREAD_LIMIT = """
import json
import resource
import sys
import time
from pathlib import Path

from sc_neurocore.studio.platform.jobs import StudioJobManager

manager = StudioJobManager(
    root=Path(sys.argv[1]),
    allowed_kinds=frozenset({"analysis", "compiler"}),
    default_timeout_seconds=15.0,
)
_soft, hard = resource.getrlimit(resource.RLIMIT_NPROC)
resource.setrlimit(resource.RLIMIT_NPROC, (0, hard))
refused = None
try:
    if sys.argv[2] == "thread":
        manager.submit(kind="analysis", owner="owner", request_id=None, task=lambda context: {})
    else:
        manager.submit_process_task(
            kind="compiler",
            owner="operator",
            request_id=None,
            task_path="tests.studio_job_tasks:process_echo_task",
            payload={"model": "lif"},
        )
except RuntimeError as exc:
    refused = str(exc)
(record,) = manager.list_records()
started = time.monotonic()
waited = manager.wait(record.job_id, timeout_seconds=10.0)
print(
    json.dumps(
        {
            "refused": refused,
            "status": record.status,
            "error": record.error,
            "waited_status": waited.status,
            "wait_seconds": time.monotonic() - started,
        }
    )
)
"""
_REGISTRATION_AT_THE_THREAD_LIMIT = """
import json
import resource
import subprocess
import sys
from pathlib import Path

from sc_neurocore.studio.platform.jobs_ledger import StudioJobLedger
from sc_neurocore.studio.platform.jobs_ledger_supervisor import supervisor_identity
from sc_neurocore.studio.platform.jobs_worker_registration import start_worker_registration

root = Path(sys.argv[1])
root.mkdir(parents=True)
ledger = StudioJobLedger(root=root)
child = subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=subprocess.PIPE)
_soft, hard = resource.getrlimit(resource.RLIMIT_NPROC)
resource.setrlimit(resource.RLIMIT_NPROC, (0, hard))
refused = None
try:
    start_worker_registration(ledger, "sj_0000000000000000", child, supervisor_identity())
except RuntimeError as exc:
    refused = str(exc)
pipe_closed = child.stdin is not None and child.stdin.closed
print(json.dumps({"refused": refused, "pipe_closed": pipe_closed, "worker_exit": child.wait(timeout=10)}))
"""


def _submit_at_the_thread_limit(root: Path, manager_kind: str) -> dict[str, Any]:
    """Submit one job from a fresh interpreter whose process limit is zero.

    Parameters
    ----------
    root : pathlib.Path
        The job root.
    manager_kind : str
        ``"thread"`` for a thread-backed job, ``"process"`` for a process-backed one.

    Returns
    -------
    dict
        The refusal, the persisted record and how long the waiter took.
    """
    return run_in_reduced_interpreter(
        Path(sys.executable), _SUBMIT_AT_THE_THREAD_LIMIT, str(root), manager_kind
    )


# ── supervisor liveness ──────────────────────────────────────────────


class TestSupervisorLiveness:
    """Keep absent supervisor metadata distinct from confirmed process exit."""

    def _identity(self, pid: int) -> str:
        return f"{socket.gethostname()}:{pid}:12345"

    @pytest.mark.parametrize(
        ("recheck", "expected"),
        [
            (ProcessLookupError(), False),
            (PermissionError(), None),
            (None, None),
        ],
        ids=["gone", "unreadable", "still-signalable"],
    )
    def test_a_process_whose_metadata_vanished_after_the_probe(
        self, monkeypatch: pytest.MonkeyPatch, recheck: BaseException | None, expected: bool | None
    ) -> None:
        """kill(0) answered, then /proc had no entry: the second probe decides."""
        calls: list[int] = []

        def kill(pid: int, number: int) -> None:
            calls.append(pid)
            if len(calls) > 1 and recheck is not None:
                raise recheck

        monkeypatch.setattr(os, "kill", kill)
        assert supervisor_is_alive(self._identity(_absent_pid())) is expected
        assert len(calls) == 2

    def test_unreadable_process_metadata_is_unknown(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Report unknown supervisor liveness when its identity metadata cannot be read."""

        def refused(*_args: object, **_kwargs: object) -> None:
            raise PermissionError("proc entry of another identity")

        monkeypatch.setattr(jobs_ledger_supervisor, "open", refused, raising=False)
        assert supervisor_is_alive(self._identity(os.getpid())) is None


# ── process groups ───────────────────────────────────────────────────


def test_a_group_this_identity_may_not_signal_is_not_gone(monkeypatch: pytest.MonkeyPatch) -> None:
    """Retain a process group when the caller lacks permission for its signal probe."""

    def killpg(group: int, number: int) -> None:
        raise PermissionError("operation not permitted")

    monkeypatch.setattr(os, "killpg", killpg)
    assert jobs_process_state.group_is_gone(12345) is False


def test_a_process_that_exits_after_the_listing_is_not_a_survivor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A /proc listing can name a process that exits before it is probed.

    That exit happens between two system calls, so the listing is made stale
    instead: it names a process that no longer exists, and the real
    ``getpgid`` then refuses it exactly as it does after such an exit.
    """
    absent = _absent_pid()
    real_listdir = os.listdir

    def stale_listing(path: str) -> list[str]:
        entries = real_listdir(path)
        return [str(absent), *entries] if path == "/proc" else entries

    monkeypatch.setattr(os, "listdir", stale_listing)
    assert jobs_process_state.group_survivors(absent) == ()


class TestWorkerGroupStopped:
    """Recheck a worker group after its recorded members cannot be identified."""

    def _call(self) -> bool:
        boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        group = _absent_pid()
        return jobs_worker_recovery.worker_group_stopped(
            f"{socket.gethostname()}:{group}:777", boot, group
        )

    @pytest.mark.parametrize(
        ("recheck", "expected"),
        [(ProcessLookupError(), True), (None, False)],
        ids=["vanished", "still-present"],
    )
    def test_a_group_without_visible_members_is_rechecked(
        self, monkeypatch: pytest.MonkeyPatch, recheck: BaseException | None, expected: bool
    ) -> None:
        """Members that leave during enumeration, or belong elsewhere, prove nothing."""
        own = os.getpid()
        probes: list[int] = []

        def killpg(group: int, number: int) -> None:
            probes.append(group)
            if len(probes) > 1 and recheck is not None:
                raise recheck

        def getpgid(pid: int) -> int:
            if pid == own:
                # Claims the probed group, but this process's own stat says otherwise.
                return ABSENT_PID
            raise ProcessLookupError(pid)

        monkeypatch.setattr(os, "killpg", killpg)
        monkeypatch.setattr(os, "getpgid", getpgid)
        assert self._call() is expected
        assert probes == [ABSENT_PID, ABSENT_PID]


# ── reaping ──────────────────────────────────────────────────────────


class UnstoppableChild:
    """A direct child in the caller's own group whose signals are refused."""

    def __init__(self, *, refuse_terminate: bool, refuse_kill: bool) -> None:
        self.pid = os.getpid()
        self.returncode: int | None = None
        self._refuse_terminate = refuse_terminate
        self._refuse_kill = refuse_kill

    def poll(self) -> int | None:
        """Keep the configured child in its running state.

        Returns
        -------
        None
            No terminal return code is available.
        """
        return None

    def terminate(self) -> None:
        """Refuse termination when configured; otherwise leave the child running.

        Raises
        ------
        PermissionError
            The configured termination signal is refused.
        """
        if self._refuse_terminate:
            raise PermissionError("signal refused by a security policy")

    def kill(self) -> None:
        """Refuse killing when configured; otherwise leave the child running.

        Raises
        ------
        PermissionError
            The configured kill signal is refused.
        """
        if self._refuse_kill:
            raise PermissionError("signal refused by a security policy")

    def wait(self, timeout: float | None = None) -> int:
        """Report that the child never becomes collectable.

        Parameters
        ----------
        timeout : float, optional
            Waiting budget included in the reported timeout.

        Raises
        ------
        subprocess.TimeoutExpired
            This child remains running for every waiting budget.
        """
        raise subprocess.TimeoutExpired("worker", timeout or 0.0)


class TestReaper:
    """Report signal and collection outcomes without losing surviving workers."""

    def test_signalling_a_group_that_is_gone_is_not_an_error(self) -> None:
        """Accept a signal target that disappeared before the signal was sent."""
        jobs_reaper._signal_group(_absent_pid(), signal.SIGTERM)

    @pytest.mark.parametrize(
        ("refuse_terminate", "refuse_kill"),
        [(True, False), (False, True), (False, False)],
        ids=["terminate-refused", "kill-refused", "both-ignored"],
    )
    def test_a_child_sharing_the_supervisor_group_that_will_not_stop_is_reported(
        self, refuse_terminate: bool, refuse_kill: bool
    ) -> None:
        # A stand-in for the one Popen that cannot be produced: the kernel refusing both signals.
        """Report the surviving direct child without claiming its supervisor group."""
        child: Any = UnstoppableChild(refuse_terminate=refuse_terminate, refuse_kill=refuse_kill)
        report = reap_process_group(
            child,
            terminate_grace_seconds=0.01,
            kill_grace_seconds=0.01,
        )
        assert report.outcome == "unreaped"
        assert report.survivors == (os.getpid(),)
        assert report.group_id is None

    def test_collecting_a_child_that_is_still_running_does_not_block(self) -> None:
        """Leave an executing child's return code unset without waiting for its exit."""
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        try:
            started = time.monotonic()
            jobs_reaper._collect(child)
            assert child.returncode is None
            assert time.monotonic() - started < 5.0
        finally:
            child.kill()
            child.wait(timeout=10)


# ── thread-backed jobs ───────────────────────────────────────────────


class TestThreadStartRefused:
    """Retain failed job state when supervisor or worker thread startup fails."""

    def test_a_supervisor_that_cannot_start_fails_the_job(self, tmp_path: Path) -> None:
        """Persist supervisor startup failure and release the job completion waiter.

        A fresh interpreter lowers its own process limit to zero before it
        submits, so the kernel refuses the supervisor thread.

        Parameters
        ----------
        tmp_path : pathlib.Path
            The job root.
        """
        answer = _submit_at_the_thread_limit(tmp_path / "jobs", "thread")
        assert answer["refused"] == "can't start new thread"
        assert (answer["status"], answer["error"]) == (
            "failed",
            "Studio job could not start: can't start new thread",
        )
        assert answer["waited_status"] == "failed"
        assert answer["wait_seconds"] < 5.0

    def test_a_worker_that_cannot_start_fails_the_job(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Retain the worker startup refusal after its supervisor has started."""
        manager = _manager(tmp_path / "jobs")
        created: list[int] = []

        class SecondRefused(threading.Thread):
            def start(self) -> None:
                created.append(1)
                if len(created) > 1:
                    raise RuntimeError("can't start new thread")
                super().start()

        monkeypatch.setattr(jobs_manager_thread, "threading", _threading_with(SecondRefused))
        job = manager.submit(kind="analysis", owner="owner", request_id=None, task=lambda ctx: {})
        record = manager.wait(job.job_id, timeout_seconds=10.0)
        assert record.status == "failed"
        assert record.error == "Studio worker could not start: can't start new thread"

    def test_a_worker_whose_start_errs_after_starting_is_still_supervised(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Cancel the executing worker while retaining its reported startup error."""
        manager = _manager(tmp_path / "jobs")
        created: list[int] = []

        class SecondErrs(threading.Thread):
            def start(self) -> None:
                created.append(1)
                super().start()
                if len(created) > 1:
                    raise RuntimeError("thread start reported an error after starting")

        def task(context: StudioJobContext) -> dict[str, object]:
            deadline = time.monotonic() + 5.0
            while not context.cancelled and time.monotonic() < deadline:
                time.sleep(0.01)
            return {"stopped_by_cancellation": context.cancelled}

        monkeypatch.setattr(jobs_manager_thread, "threading", _threading_with(SecondErrs))
        job = manager.submit(kind="analysis", owner="owner", request_id=None, task=task)
        record = manager.wait(job.job_id, timeout_seconds=10.0)
        # The worker ran, was told to stop, and the start error is what the record keeps.
        assert record.status == "failed"
        assert record.error == "thread start reported an error after starting"


# ── process-backed jobs ──────────────────────────────────────────────


def _unreaped_after_reaping(
    monkeypatch: pytest.MonkeyPatch,
) -> list[ReapReport]:
    """Reap for real, then report the group as surviving, as a stuck descendant would."""
    reports: list[ReapReport] = []

    def reap(process: subprocess.Popen[bytes], **options: Any) -> ReapReport:
        real = reap_process_group(process, **options)
        report = ReapReport(
            outcome="unreaped",
            group_id=real.group_id,
            returncode=real.returncode,
            duration_seconds=real.duration_seconds,
            survivors=(process.pid,),
        )
        reports.append(report)
        return report

    monkeypatch.setattr(jobs_process_protocol, "reap_process_group", reap)
    return reports


def _submit(
    manager: StudioJobManager, task: str, payload: dict[str, object], **options: Any
) -> str:
    record = manager.submit_process_task(
        kind="compiler",
        owner="operator",
        request_id=None,
        task_path=f"tests.studio_job_tasks:{task}",
        payload=payload,
        **options,
    )
    return record.job_id


class TestProcessSupervision:
    """Retain worker cleanup outcomes beside process-job failures and cancellation."""

    def test_a_worker_whose_registration_cannot_start_is_reaped_and_failed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Record registration failure and any survivor reported after real reaping."""
        manager = _manager(tmp_path / "jobs")
        reports = _unreaped_after_reaping(monkeypatch)

        def refuse(*_args: object) -> None:
            raise RuntimeError("registration thread refused")

        monkeypatch.setattr(jobs_process_protocol, "start_worker_registration", refuse)
        job_id = _submit(manager, "process_sleep_task", {"seconds": 10.0})
        record = manager.wait(job_id, timeout_seconds=30.0)
        assert record.status == "failed"
        assert record.error is not None
        assert record.error.startswith("Studio worker could not start: registration thread refused")
        assert "was not reaped" in record.error
        assert len(reports) == 1

    def test_a_ledger_that_cannot_be_read_fails_the_job_and_stops_the_worker(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Stop work after ledger observation fails and retain any reported survivor."""
        manager = _manager(tmp_path / "jobs")
        reports = _unreaped_after_reaping(monkeypatch)
        job_id = _submit(manager, "process_sleep_task", {"seconds": 10.0})
        deadline = time.monotonic() + 30.0
        while manager.record(job_id).status != "running":
            assert time.monotonic() < deadline
            time.sleep(0.02)
        real_record = manager._ledger.record

        def unreadable(requested: str) -> Any:
            if requested == job_id and threading.current_thread() is not threading.main_thread():
                raise sqlite3.OperationalError("disk I/O error")
            return real_record(requested)

        monkeypatch.setattr(manager._ledger, "record", unreadable)
        assert manager._done_events[job_id].wait(30.0)
        monkeypatch.setattr(manager._ledger, "record", real_record)
        record = manager.record(job_id)
        assert record.status == "failed"
        assert record.error is not None
        assert record.error.startswith("Studio cancellation observation failed: disk I/O error.")
        assert "was not reaped" in record.error
        assert reports

    def test_a_cancelled_worker_that_survives_is_reported(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Keep cancellation terminal while disclosing that worker cleanup was incomplete."""
        manager = _manager(tmp_path / "jobs")
        _unreaped_after_reaping(monkeypatch)
        job_id = _submit(manager, "process_sleep_task", {"seconds": 10.0})
        deadline = time.monotonic() + 30.0
        while manager.record(job_id).status != "running":
            assert time.monotonic() < deadline
            time.sleep(0.02)
        manager.cancel(job_id)
        record = manager.wait(job_id, timeout_seconds=30.0)
        assert record.status == "cancelled"
        assert record.error is not None and "was not reaped" in record.error

    def test_a_timed_out_worker_that_survives_is_reported(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Keep the timeout reason together with its unreaped process-group report."""
        manager = _manager(tmp_path / "jobs")
        _unreaped_after_reaping(monkeypatch)
        job_id = _submit(manager, "process_sleep_task", {"seconds": 10.0}, timeout_seconds=1.0)
        record = manager.wait(job_id, timeout_seconds=30.0)
        assert record.status == "timed_out"
        assert record.error is not None
        assert record.error.startswith("Studio job exceeded its timeout. The worker process group")

    def test_a_finished_worker_whose_group_survives_is_failed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Refuse successful completion when the worker's process group remains unreaped."""
        manager = _manager(tmp_path / "jobs")
        _unreaped_after_reaping(monkeypatch)
        job_id = _submit(manager, "process_echo_task", {"model": "lif"})
        record = manager.wait(job_id, timeout_seconds=30.0)
        assert record.status == "failed"
        assert record.error is not None and record.error.startswith(
            "The worker process group was not reaped"
        )

    def test_a_process_supervisor_that_cannot_start_fails_the_job(self, tmp_path: Path) -> None:
        """Persist failed process-supervisor startup and release its completion waiter.

        A fresh interpreter lowers its own process limit to zero before it
        submits, so the kernel refuses the supervisor thread before any worker.

        Parameters
        ----------
        tmp_path : pathlib.Path
            The job root.
        """
        answer = _submit_at_the_thread_limit(tmp_path / "jobs", "process")
        assert answer["refused"] == "can't start new thread"
        assert answer["status"] == "failed"
        assert answer["waited_status"] == "failed"
        assert answer["wait_seconds"] < 5.0


def test_a_registration_thread_that_cannot_start_closes_the_worker_pipe(tmp_path: Path) -> None:
    """Close the startup grant pipe so the actual child can observe end of input.

    A fresh interpreter starts the worker child first, then lowers its own
    process limit to zero, so the kernel refuses the registration thread.

    Parameters
    ----------
    tmp_path : pathlib.Path
        The job root.
    """
    answer = run_in_reduced_interpreter(
        Path(sys.executable), _REGISTRATION_AT_THE_THREAD_LIMIT, str(tmp_path / "jobs")
    )
    assert answer["refused"] == "can't start new thread"
    assert answer["pipe_closed"] is True
    # The worker sees end of input instead of waiting for a grant forever.
    assert answer["worker_exit"] == 0


# ── purge ────────────────────────────────────────────────────────────


def _completed_job(manager: StudioJobManager) -> str:
    def task(context: StudioJobContext) -> dict[str, object]:
        context.write_artifact("proof.txt", "retained evidence")
        return {}

    job = manager.submit(kind="analysis", owner="owner", request_id=None, task=task)
    assert manager.wait(job.job_id, 5.0).status == "completed"
    assert manager._done_events[job.job_id].wait(5.0)
    return job.job_id


def _exchange_after_clear(monkeypatch: pytest.MonkeyPatch, target: Path) -> None:
    """Exchange a real directory after its open descriptor has been cleared."""
    clear = jobs_purge_recovery._clear_directory

    def exchange(descriptor: int) -> None:
        clear(descriptor)
        target.rename(target.with_name(f"{target.name}-displaced"))
        target.mkdir()
        (target / "replacement.txt").write_text("another directory")

    monkeypatch.setattr(jobs_purge_recovery, "_clear_directory", exchange)


def _occupy_destination_during_move(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the rename destination exist, then invoke the real atomic move."""
    move = jobs_purge_paths.move_without_replace

    def occupied(source: Path, destination: Path) -> bool:
        destination.mkdir()
        (destination / "replacement.txt").write_text("another directory")
        return move(source, destination)

    monkeypatch.setattr(jobs_purge_paths, "move_without_replace", occupied)


def _exchange_after_move(monkeypatch: pytest.MonkeyPatch) -> None:
    """Move the owned directory, then place another inode at its destination."""
    move = jobs_purge_paths.move_without_replace

    def exchanged(source: Path, destination: Path) -> bool:
        moved = move(source, destination)
        assert moved
        destination.rename(destination.with_name(f"{destination.name}-displaced"))
        destination.mkdir()
        (destination / "replacement.txt").write_text("another directory")
        return moved

    monkeypatch.setattr(jobs_purge_paths, "move_without_replace", exchanged)


class TestOwnedDirectoryRemoval:
    """Remove job directories only while their filesystem identity remains owned."""

    def test_a_missing_directory_is_not_reported_removed(self, tmp_path: Path) -> None:
        """Return no removal claim for an absent directory."""
        assert jobs_purge_recovery._remove_owned_directory(tmp_path / "missing", 1, 1) is False

    def test_a_directory_with_another_identity_is_left_alone(self, tmp_path: Path) -> None:
        """Preserve another inode and its contents at the requested cleanup path."""
        target = tmp_path / "staged"
        target.mkdir()
        (target / "kept.txt").write_text("not ours")
        identity = target.stat()
        assert (
            jobs_purge_recovery._remove_owned_directory(
                target, identity.st_dev, identity.st_ino + 1
            )
            is False
        )
        assert (target / "kept.txt").read_text() == "not ours"

    def test_a_path_exchanged_while_it_was_cleared_is_not_removed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Preserve a replacement directory installed during descriptor-based cleanup."""
        target = tmp_path / "staged"
        target.mkdir()
        identity = target.stat()
        _exchange_after_clear(monkeypatch, target)
        assert (
            jobs_purge_recovery._remove_owned_directory(target, identity.st_dev, identity.st_ino)
            is False
        )
        assert (target / "replacement.txt").read_text() == "another directory"
        assert target.stat().st_ino != identity.st_ino


class TestPurgeRecoveryPhases:
    """Recover retained job artifacts without erasing unresolved purge intentions."""

    def _departed(self) -> str:
        return subprocess.run(
            [
                sys.executable,
                "-c",
                "from sc_neurocore.studio.platform.jobs_ledger_supervisor "
                "import supervisor_identity; print(supervisor_identity())",
            ],
            capture_output=True,
            text=True,
            timeout=30.0,
            check=True,
        ).stdout.strip()

    def _journal(self, manager: StudioJobManager, job_id: str, state: str, identity: Any) -> None:
        with manager._ledger.transaction() as connection:
            connection.execute(
                "INSERT INTO job_purges VALUES(?,?,?,?,?)",
                (job_id, self._departed(), identity.st_dev, identity.st_ino, state),
            )

    def _pending(self, manager: StudioJobManager, job_id: str) -> str | None:
        row = (
            manager._ledger.connection()
            .execute("SELECT state FROM job_purges WHERE job_id=?", (job_id,))
            .fetchone()
        )
        return None if row is None else str(row["state"])

    def test_a_staged_directory_is_restored_when_the_purge_never_committed(
        self, tmp_path: Path
    ) -> None:
        """Restore staged artifacts and clear the uncommitted purge intention."""
        manager = _manager(tmp_path)
        job_id = _completed_job(manager)
        work_dir = tmp_path / job_id
        identity = work_dir.stat()
        work_dir.rename(tmp_path / f".purge-{job_id}")
        self._journal(manager, job_id, "prepared", identity)
        assert jobs_purge_recovery.recover_purges(manager) == (job_id,)
        assert (work_dir / "proof.txt").read_text() == "retained evidence"
        assert self._pending(manager, job_id) is None

    def test_both_the_original_and_a_staged_copy_leave_the_intent_pending(
        self, tmp_path: Path
    ) -> None:
        """Keep the prepared intention when both possible artifact locations exist."""
        manager = _manager(tmp_path)
        job_id = _completed_job(manager)
        identity = (tmp_path / job_id).stat()
        (tmp_path / f".purge-{job_id}").mkdir()
        self._journal(manager, job_id, "prepared", identity)
        assert jobs_purge_recovery.recover_purges(manager) == ()
        assert self._pending(manager, job_id) == "prepared"

    def test_a_restore_that_loses_its_race_leaves_the_intent_pending(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Keep staged evidence and the prepared intention when restore is occupied."""
        manager = _manager(tmp_path)
        job_id = _completed_job(manager)
        work_dir = tmp_path / job_id
        identity = work_dir.stat()
        work_dir.rename(tmp_path / f".purge-{job_id}")
        self._journal(manager, job_id, "prepared", identity)
        _occupy_destination_during_move(monkeypatch)
        assert jobs_purge_recovery.recover_purges(manager) == ()
        assert self._pending(manager, job_id) == "prepared"
        assert (work_dir / "replacement.txt").read_text() == "another directory"
        assert (tmp_path / f".purge-{job_id}" / "proof.txt").exists()

    def test_a_cleanup_that_cannot_prove_removal_is_marked_ambiguous(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Mark cleanup ambiguous when another directory replaces the staged inode."""
        manager = _manager(tmp_path)
        job_id = _completed_job(manager)
        work_dir = tmp_path / job_id
        identity = work_dir.stat()
        work_dir.rename(tmp_path / f".purge-{job_id}")
        manager._ledger.delete(job_id)
        self._journal(manager, job_id, "cleanup_started", identity)
        staged = tmp_path / f".purge-{job_id}"
        _exchange_after_clear(monkeypatch, staged)
        assert jobs_purge_recovery.recover_purges(manager) == ()
        assert self._pending(manager, job_id) == "ambiguous"
        assert (staged / "replacement.txt").read_text() == "another directory"

    def test_recovery_for_one_job_leaves_other_intents_untouched(self, tmp_path: Path) -> None:
        """Recover only the selected job while retaining another prepared intention."""
        manager = _manager(tmp_path)
        first, second = _completed_job(manager), _completed_job(manager)
        for job_id in (first, second):
            identity = (tmp_path / job_id).stat()
            (tmp_path / job_id).rename(tmp_path / f".purge-{job_id}")
            self._journal(manager, job_id, "prepared", identity)
        assert jobs_purge_recovery.recover_purges(manager, own_job=first) == (first,)
        assert self._pending(manager, second) == "prepared"


class TestPurgeCommit:
    """Commit purge state only while its owned artifacts remain identifiable."""

    def test_a_move_that_loses_its_race_rejects_the_purge_and_keeps_the_job(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Retain the job and its evidence when another directory occupies staging."""
        manager = _manager(tmp_path)
        job_id = _completed_job(manager)
        _occupy_destination_during_move(monkeypatch)
        with pytest.raises(StudioJobRejected, match="pending purge requiring recovery"):
            manager.purge_terminal_record(job_id)
        assert manager.record(job_id).status == "completed"
        assert (tmp_path / job_id / "proof.txt").read_text() == "retained evidence"
        assert (tmp_path / f".purge-{job_id}" / "replacement.txt").exists()

    def test_a_directory_exchanged_during_the_move_rejects_the_purge(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Reject an exchanged staging inode while preserving both sets of contents."""
        manager = _manager(tmp_path)
        job_id = _completed_job(manager)
        _exchange_after_move(monkeypatch)
        with pytest.raises(StudioJobRejected, match="identity changed during move"):
            manager.purge_terminal_record(job_id)
        assert manager.record(job_id).status == "completed"
        assert (tmp_path / f".purge-{job_id}" / "replacement.txt").exists()
        assert (tmp_path / f".purge-{job_id}-displaced" / "proof.txt").exists()

    def test_a_job_deleted_between_preparation_and_commit_is_forgotten(
        self, tmp_path: Path
    ) -> None:
        """Report concurrent record deletion and remove its obsolete completion waiter."""
        manager = _manager(tmp_path)
        job_id = _completed_job(manager)
        statements: list[str] = []
        other = sqlite3.connect(manager._ledger.path, timeout=10.0)

        def delete_after_prepare(statement: str) -> None:
            if (
                any("'prepared'" in text for text in statements)
                and statements[-1] == "COMMIT"
                and statement.startswith("BEGIN")
            ):
                other.execute("DELETE FROM jobs WHERE job_id=?", (job_id,))
                other.commit()
            statements.append(statement)

        connection = manager._ledger.connection()
        connection.set_trace_callback(delete_after_prepare)
        try:
            # The record another writer removed is reported missing, as for any unknown job.
            with pytest.raises(KeyError, match=job_id):
                manager.purge_terminal_record(job_id)
        finally:
            connection.set_trace_callback(None)
            other.close()
        assert job_id not in manager._done_events

    def test_a_cleanup_left_pending_is_reported(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Report pending recovery without removing the replacement directory."""
        manager = _manager(tmp_path)
        job_id = _completed_job(manager)
        staged = tmp_path / f".purge-{job_id}"
        _exchange_after_clear(monkeypatch, staged)
        with pytest.raises(StudioJobRejected, match="cleanup remains pending recovery"):
            manager.purge_terminal_record(job_id)
        assert (staged / "replacement.txt").read_text() == "another directory"


# ── remaining boundaries ─────────────────────────────────────────────


def test_a_transaction_that_cannot_begin_rolls_nothing_back(tmp_path: Path) -> None:
    """Another writer holds the database; BEGIN fails and no transaction exists to undo."""
    manager = _manager(tmp_path)
    ledger = manager._ledger
    ledger.connection().execute("PRAGMA busy_timeout=0")
    holder = sqlite3.connect(ledger.path, timeout=0.0, isolation_level=None)
    holder.execute("BEGIN IMMEDIATE")
    try:
        with pytest.raises(sqlite3.OperationalError, match="locked"), ledger.transaction():
            pass
        assert not ledger.connection().in_transaction
    finally:
        holder.execute("ROLLBACK")
        holder.close()


class TestProcessStart:
    """Persist child-creation and registration failures with their cleanup outcomes."""

    def test_a_worker_the_host_cannot_fork_fails_the_job(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Persist the process-creation refusal before a worker can be admitted."""
        manager = _manager(tmp_path / "jobs")

        def refused(*_args: object, **_kwargs: object) -> None:
            raise OSError(11, "Resource temporarily unavailable")

        monkeypatch.setattr(subprocess, "Popen", refused)
        job_id = _submit(manager, "process_echo_task", {"model": "lif"})
        record = manager.wait(job_id, timeout_seconds=30.0)
        assert record.status == "failed"
        assert record.error == (
            "Studio worker could not start: [Errno 11] Resource temporarily unavailable"
        )

    def test_a_refused_registration_whose_worker_is_reaped_says_only_why(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Retain registration failure without falsely reporting a collected survivor."""
        manager = _manager(tmp_path / "jobs")

        def refuse(*_args: object) -> None:
            raise RuntimeError("registration thread refused")

        monkeypatch.setattr(jobs_process_protocol, "start_worker_registration", refuse)
        job_id = _submit(manager, "process_sleep_task", {"seconds": 10.0})
        record = manager.wait(job_id, timeout_seconds=30.0)
        assert record.status == "failed"
        assert record.error == "Studio worker could not start: registration thread refused"


@pytest.mark.parametrize("read_error", [errno.EACCES, errno.EMFILE])
def test_an_unreadable_thread_is_not_confirmed_exited(read_error: int) -> None:
    """Retain uncertain liveness when the kernel refuses an actual task-stat read.

    Parameters
    ----------
    read_error : int
        Kernel refusal for regular read-only opens; directory opens still work.
    """
    result = run_refused(
        "import os\n"
        "from sc_neurocore.studio.platform.jobs_process_state import (\n"
        "    group_is_gone, group_survivors, process_exited)\n"
        "os.setsid()\n"
        "pid = os.getpid()\n"
        "before = process_exited(pid)\n"
        "install_refusals(REFUSALS)\n"
        "after = process_exited(pid)\n"
        "group_gone = group_is_gone(os.getpgrp())\n"
        "survivor = pid in group_survivors(os.getpgrp())\n"
        "try:\n"
        "    with open(f'/proc/{pid}/task/{pid}/stat') as stream:\n"
        "        stream.read()\n"
        "except OSError as error:\n"
        "    refused = error.errno\n"
        "else:\n"
        "    raise AssertionError('The actual task-stat read was not refused')\n"
        "print(json.dumps({'before': before, 'after': after, 'read_error': refused,\n"
        "    'group_gone': group_gone, 'survivor': survivor,\n"
        "    'tasks_visible': str(pid) in os.listdir(f'/proc/{pid}/task')}))\n",
        [Refusal("openat", read_error, os.O_RDONLY | os.O_CLOEXEC, 2)],
    )
    assert result == {
        "before": False,
        "after": False,
        "read_error": read_error,
        "group_gone": False,
        "survivor": True,
        "tasks_visible": True,
    }


class TestNonReplacingMove:
    """Preserve existing paths when an atomic non-overwriting move cannot proceed."""

    def test_an_occupied_destination_is_refused_not_overwritten(self, tmp_path: Path) -> None:
        """Retain the source and destination contents after an occupied move."""
        source, destination = tmp_path / "source", tmp_path / "destination"
        source.mkdir()
        destination.mkdir()
        (destination / "kept.txt").write_text("existing")
        assert jobs_purge_paths.move_without_replace(source, destination) is False
        assert source.is_dir() and (destination / "kept.txt").read_text() == "existing"

    def test_a_missing_source_raises_with_both_paths(self, tmp_path: Path) -> None:
        """Identify both paths when the source of an atomic move is absent."""
        with pytest.raises(FileNotFoundError) as raised:
            jobs_purge_paths.move_without_replace(tmp_path / "missing", tmp_path / "target")
        assert raised.value.filename == str(tmp_path / "missing")
        assert raised.value.filename2 == str(tmp_path / "target")

    def test_a_libc_without_renameat2_refuses_rather_than_falling_back(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Refuse an unavailable atomic primitive instead of attempting an overwriting move."""
        monkeypatch.setattr(ctypes, "CDLL", lambda *_args, **_kwargs: types.SimpleNamespace())
        with pytest.raises(OSError, match="Atomic non-overwriting rename is unavailable"):
            jobs_purge_paths.move_without_replace(tmp_path / "a", tmp_path / "b")


def test_a_restored_directory_with_another_identity_leaves_the_intent_pending(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Preserve displaced evidence and its intention after a replacement wins restore."""
    phases = TestPurgeRecoveryPhases()
    manager = _manager(tmp_path)
    job_id = _completed_job(manager)
    work_dir = tmp_path / job_id
    identity = work_dir.stat()
    work_dir.rename(tmp_path / f".purge-{job_id}")
    phases._journal(manager, job_id, "prepared", identity)
    _exchange_after_move(monkeypatch)
    assert jobs_purge_recovery.recover_purges(manager) == ()
    assert phases._pending(manager, job_id) == "prepared"
    assert (work_dir / "replacement.txt").read_text() == "another directory"
    assert (tmp_path / f"{job_id}-displaced" / "proof.txt").exists()


def test_a_group_that_outlives_sigkill_is_reported_unreaped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A member stuck in the kernel keeps its group; SIGKILL cannot make it leave."""
    worker = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True
    )
    try:
        monkeypatch.setattr(jobs_reaper, "group_is_gone", lambda _group: False)
        report = reap_process_group(
            worker,
            owned_group_id=worker.pid,
            terminate_grace_seconds=0.05,
            kill_grace_seconds=0.05,
        )
        assert report.outcome == "unreaped"
        assert report.group_id == worker.pid
    finally:
        if worker.poll() is None:
            worker.kill()
        worker.wait(timeout=10)
