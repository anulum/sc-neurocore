# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Capacity recovery after actual supervisor death

"""Recover slots only when actual process death proves the work is gone."""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from sc_neurocore.studio.platform.jobs import StudioJobManager
from sc_neurocore.studio.platform.jobs_admission import StudioJobQueueFull
from sc_neurocore.studio.platform.jobs_process_state import group_survivors
from sc_neurocore.studio.platform.jobs_models import StudioJobRejected
from sc_neurocore.studio.platform.jobs_ledger_supervisor import supervisor_identity
from sc_neurocore.studio.platform.jobs_worker_registration import REGISTRATION_GRANT_SECONDS
from sc_neurocore.studio.platform.jobs_worker_recovery import worker_group_hold_reason
from tests.studio_jobs_support import job_interpreter
from tests.studio_seccomp_support import run_child


@pytest.mark.parametrize(
    "metadata",
    ["valid", "missing", "foreign", "bad-boot", "wrong-owner", "unknown-owner", "blob-boot"],
)
def test_dead_supervisor_does_not_release_a_live_orphan_process(
    tmp_path: Path, metadata: str
) -> None:
    """A process worker can survive its supervisor; recovery must retain its slot."""
    manager = StudioJobManager(
        root=tmp_path,
        allowed_kinds=frozenset({"analysis"}),
        default_timeout_seconds=10.0,
        max_concurrent_jobs=1,
        max_queued_jobs=0,
    )
    script = """
import threading
m=StudioJobManager(root=Path(sys.argv[1]),allowed_kinds=frozenset({'analysis'}),
    default_timeout_seconds=20.0,max_concurrent_jobs=1,max_queued_jobs=0)
m.submit_process_task(kind='analysis',owner='child',request_id=None,
    task_path='tests.studio_job_tasks:peer_cancel_process_task',payload={})
threading.Event().wait(30)
"""
    try:
        with job_interpreter(script, str(tmp_path)) as child:
            _check_orphan(manager, child, tmp_path, metadata)
    finally:
        manager.close()


def _require_worker_leader(pid: int, identity: str) -> None:
    """Refuse to signal an unrelated group even when assertions are disabled."""
    if pid <= 1 or pid == os.getpgrp() or os.getpgid(pid) != pid:
        raise AssertionError("Worker is not an independent group leader")
    if identity.endswith(":0") or supervisor_identity(pid) != identity:
        raise AssertionError("Worker generation is unknown or changed")


def _check_orphan(
    manager: StudioJobManager, child: subprocess.Popen[bytes], tmp_path: Path, metadata: str
) -> None:
    """Observe a real worker after supervisor imports and check its reservation until reaping."""
    worker_pid: int | None = None
    identity = ""
    try:
        # The manager admits the job and commits its worker before the task
        # may run. Distinguish registration stalls from an unresponsive task.
        deadline = time.monotonic() + REGISTRATION_GRANT_SECONDS
        supervisor = supervisor_identity(child.pid)
        while True:
            row = (
                manager._ledger.connection()
                .execute(
                    "SELECT job_id, group_id, worker_identity FROM job_workers WHERE supervisor=?",
                    (supervisor,),
                )
                .fetchone()
            )
            if row is not None:
                break
            assert child.poll() is None
            assert time.monotonic() < deadline, "Supervisor did not register its worker"
            time.sleep(0.01)
        candidate = int(row["group_id"])
        identity = str(row["worker_identity"])
        _require_worker_leader(candidate, identity)
        worker_pid = candidate
        marker = tmp_path / row["job_id"] / "worker.pid"
        deadline = time.monotonic() + 5.0
        while not marker.is_file():
            assert child.poll() is None
            assert time.monotonic() < deadline, "Registered worker did not publish its PID"
            time.sleep(0.01)
        assert list(tmp_path.glob("sj_*/worker.pid")) == [marker]
        assert int(marker.read_text()) == worker_pid
        _require_worker_leader(worker_pid, identity)
        # Fault-inject an unschedulable group, including its independent guard.
        # Recovery must retain custody even when automatic cleanup cannot run.
        os.killpg(worker_pid, signal.SIGSTOP)
        child.kill()
        child.wait(timeout=3.0)
        decisions = manager.reconcile()
        assert len(decisions) == 1 and decisions[0].status == "interrupted"
        os.kill(worker_pid, 0)
        assert manager._admission.snapshot().running == 1
        assert manager.process_reservation_hold(decisions[0].job_id) == "group_present"
        retained = manager.list_records()
        with pytest.raises(StudioJobRejected, match="capacity"):
            manager.purge_terminal_record(decisions[0].job_id)
        with pytest.raises(StudioJobRejected, match="capacity"):
            manager._ledger.delete(decisions[0].job_id)
        assert manager.list_records() == retained
        assert marker.is_file()
        with pytest.raises(StudioJobQueueFull):
            manager.submit(kind="analysis", owner="observer", request_id=None, task=lambda ctx: {})
    finally:
        if child.poll() is None:
            child.kill()
        child.wait(timeout=3.0)
        if worker_pid is not None:
            try:
                # A late marker is never authority to signal a process group.
                _require_worker_leader(worker_pid, identity)
                os.killpg(worker_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            deadline = time.monotonic() + 3.0
            # A zombie has stopped executing but still holds its group identity.
            while True:
                try:
                    os.killpg(worker_pid, 0)
                except ProcessLookupError:
                    break
                assert time.monotonic() < deadline, "Kernel still reports the orphan group"
                time.sleep(0.01)
            assert not group_survivors(worker_pid), "Test worker group survived cleanup"
    before = manager.list_records()
    with manager._ledger.transaction() as connection:
        if metadata == "missing":
            connection.execute("DELETE FROM job_workers")
        elif metadata == "foreign":
            connection.execute("UPDATE job_workers SET worker_identity='foreign-host:1:1'")
        elif metadata == "bad-boot":
            connection.execute("UPDATE job_workers SET boot_id='not-a-boot-id'")
        elif metadata == "wrong-owner":
            connection.execute("UPDATE job_workers SET supervisor='different-owner'")
        elif metadata == "unknown-owner":
            connection.execute("UPDATE admission_reservations SET supervisor=NULL")
        elif metadata == "blob-boot":
            connection.execute("UPDATE job_workers SET boot_id=?", (b"invalid",))
    job_id = before[0].job_id
    expected = {
        "valid": "awaiting_reconciliation",
        "missing": "registration_missing",
        "foreign": "identity_invalid",
        "bad-boot": "boot_invalid",
        "wrong-owner": "registration_mismatch",
        "unknown-owner": "supervisor_unknown",
        "blob-boot": "boot_invalid",
    }[metadata]
    if metadata == "valid":
        _verify_unreadable_boot(tmp_path, job_id)
    assert manager.process_reservation_hold(job_id) == expected
    assert manager.status().admission["running"] == 1
    assert manager.list_records() == before
    manager.reconcile()
    assert manager.process_reservation_hold(job_id) == (None if metadata == "valid" else expected)
    assert manager._admission.snapshot().running == (0 if metadata == "valid" else 1)
    assert manager.list_records() == before
    if metadata == "valid":
        job_id = before[0].job_id
        assert manager.purge_terminal_record(job_id) == before[0]
        assert not (tmp_path / job_id).exists()
        assert manager.list_records() == ()
        assert (
            manager._ledger.connection()
            .execute("SELECT COUNT(*) FROM job_workers WHERE job_id=?", (job_id,))
            .fetchone()[0]
            == 0
        )
        assert manager.transitions(job_id) == ()


def _verify_unreadable_boot(root: Path, job_id: str) -> None:
    """Verify that a second operator without free descriptors cannot certify release."""
    result = run_child(
        """
import json, resource, sys
from pathlib import Path
from sc_neurocore.studio.platform.jobs import StudioJobManager

observer = StudioJobManager(root=Path(sys.argv[1]), allowed_kinds=frozenset({"analysis"}),
    default_timeout_seconds=10.0, max_concurrent_jobs=1, max_queued_jobs=0, reconcile=False)
job = sys.argv[2]
limits = resource.getrlimit(resource.RLIMIT_NOFILE)
try:
    before = observer.process_reservation_hold(job)
    resource.setrlimit(resource.RLIMIT_NOFILE, (0, limits[1]))
    try:
        held = observer.process_reservation_hold(job)
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, limits)
    print(json.dumps({"before": before, "held": held,
        "after": observer.process_reservation_hold(job)}))
finally:
    observer.close()
""",
        arguments=(str(root), job_id),
    )
    assert result == {
        "before": "awaiting_reconciliation",
        "held": "probe_failed",
        "after": "awaiting_reconciliation",
    }


@pytest.mark.parametrize("queued", [False, True])
def test_dead_supervisor_releases_queue_or_thread_capacity(tmp_path: Path, queued: bool) -> None:
    """A killed interpreter cannot retain its queued submission or in-process thread."""
    manager = StudioJobManager(
        root=tmp_path,
        allowed_kinds=frozenset({"analysis"}),
        default_timeout_seconds=10.0,
        max_concurrent_jobs=1,
        max_queued_jobs=1,
    )
    release = threading.Event()
    first = None
    if queued:
        first = manager.submit(
            kind="analysis",
            owner="owner",
            request_id=None,
            task=lambda context: (release.wait(10.0) and {}) or {},
        )
    child = subprocess.Popen(
        [
            sys.executable,
            "-c",
            """
import sys, threading
from pathlib import Path
from sc_neurocore.studio.platform.jobs import StudioJobManager
m=StudioJobManager(root=Path(sys.argv[1]),allowed_kinds=frozenset({'analysis'}),
    default_timeout_seconds=30.0,max_concurrent_jobs=1,max_queued_jobs=1)
m.submit(kind='analysis',owner='child',request_id=None,task=lambda context: threading.Event().wait(30))
threading.Event().wait(30)
""",
            str(tmp_path),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            snapshot = manager._admission.snapshot()
            if (snapshot.queued == 1) if queued else (snapshot.running == 1):
                break
            assert child.poll() is None
            time.sleep(0.01)
        assert (
            manager._admission.snapshot().queued
            if queued
            else manager._admission.snapshot().running
        ) == 1
        child.kill()
        child.communicate(timeout=3.0)
        manager.reconcile()
        release.set()
        if first is not None:
            assert manager.wait(first.job_id, 2.0).status == "completed"
        snapshot = manager._admission.snapshot()
        assert snapshot.running == snapshot.queued == 0
        fresh = manager.submit(
            kind="analysis", owner="owner", request_id=None, task=lambda context: {}
        )
        assert manager.wait(fresh.job_id, 2.0).status == "completed"
    finally:
        release.set()
        if child.poll() is None:
            child.kill()
        child.communicate(timeout=3.0)
        if first is not None:
            manager.wait(first.job_id, 2.0)


def test_a_stored_process_group_zero_is_an_invalid_identity() -> None:
    """Refuse group 0 before any probe: ``killpg(0, ...)`` addresses the caller's own group.

    The identity, boot and group are otherwise consistent with this host and boot, so
    only the group range check separates a refusal from a probe of the caller itself.
    """
    boot = Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip()
    identity = f"{socket.gethostname()}:0:123456"
    assert worker_group_hold_reason(identity, boot, 0) == "identity_invalid"
    assert worker_group_hold_reason(f"{socket.gethostname()}:1:123456", boot, 1) != (
        "identity_invalid"
    )
