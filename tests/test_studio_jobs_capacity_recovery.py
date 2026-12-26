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
import shutil
import signal
import socket
import threading
import time
from contextlib import closing
from pathlib import Path

import pytest

from sc_neurocore.studio.platform.jobs import StudioJobManager, StudioJobRecord
from sc_neurocore.studio.platform.jobs_admission import StudioJobQueueFull
from sc_neurocore.studio.platform.jobs_process_state import group_survivors
from sc_neurocore.studio.platform.jobs_models import StudioJobRejected
from sc_neurocore.studio.platform.jobs_ledger import StudioJobLedger
from sc_neurocore.studio.platform.jobs_worker_recovery import worker_group_hold_reason
from sc_neurocore.studio.platform.jobs_worker_scratch import worker_temporary_directory
from tests.studio_jobs_support import job_interpreter
from tests.studio_seccomp_support import run_child
from tests.studio_job_process_support import supervised_worker
from tools.host_limits import time_limit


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
        default_timeout_seconds=time_limit(10.0),
        max_concurrent_jobs=1,
        max_queued_jobs=0,
    )

    with closing(manager), closing(StudioJobLedger(root=tmp_path)) as ledger:
        _check_orphan(manager, ledger, metadata)


def _check_orphan(manager: StudioJobManager, ledger: StudioJobLedger, metadata: str) -> None:
    """Verify the reservation through supervisor death, reaping and reconciliation."""
    tmp_path = ledger.path.parent
    task = "tests.studio_job_tasks:peer_cancel_process_task"
    with supervised_worker(ledger, task, timeout_seconds=time_limit(20.0)) as worker:
        worker_pid = worker.group
        child = worker.supervisor
        # Fault-inject an unschedulable group, including its independent guard.
        # Recovery must retain custody even when automatic cleanup cannot run.
        os.killpg(worker_pid, signal.SIGSTOP)
        child.kill()
        child.wait(timeout=time_limit(3.0))
        decisions = manager.reconcile()
        assert len(decisions) == 1 and decisions[0].status == "interrupted"
        os.kill(worker_pid, 0)
        assert manager.status().admission["running"] == 1
        assert manager.process_reservation_hold(decisions[0].job_id) == "group_present"
        retained = manager.list_records()
        with pytest.raises(StudioJobRejected, match="capacity"):
            manager.purge_terminal_record(decisions[0].job_id)
        with pytest.raises(StudioJobRejected, match="capacity"):
            ledger.delete(decisions[0].job_id)
        assert manager.list_records() == retained
        assert worker.marker.is_file()
        with pytest.raises(StudioJobQueueFull):
            manager.submit(kind="analysis", owner="observer", request_id=None, task=lambda ctx: {})

    # A zombie has stopped executing but still holds its group identity.
    deadline = time.monotonic() + time_limit(3.0)
    while True:
        try:
            os.killpg(worker_pid, 0)
        except ProcessLookupError:
            break
        assert time.monotonic() < deadline, "Kernel still reports the orphan group"
        time.sleep(0.01)
    assert not group_survivors(worker_pid), "Test worker group survived cleanup"
    before = manager.list_records()
    with ledger.transaction() as connection:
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
    assert manager.status().admission["running"] == (0 if metadata == "valid" else 1)
    assert manager.list_records() == before
    # A job whose worker cannot be judged keeps its working files as well.
    temporary = worker_temporary_directory(manager.root / job_id)
    assert temporary.is_dir() is (metadata != "valid")
    if metadata != "valid":
        shutil.rmtree(temporary)
    if metadata == "valid":
        job_id = before[0].job_id
        assert manager.purge_terminal_record(job_id) == before[0]
        assert not (tmp_path / job_id).exists()
        assert manager.list_records() == ()
        assert (
            ledger.connection()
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
from tools.host_limits import time_limit
from pathlib import Path
from sc_neurocore.studio.platform.jobs import StudioJobManager

observer = StudioJobManager(root=Path(sys.argv[1]), allowed_kinds=frozenset({"analysis"}),
    default_timeout_seconds=time_limit(10.0), max_concurrent_jobs=1, max_queued_jobs=0, reconcile=False)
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
        default_timeout_seconds=time_limit(10.0),
        max_concurrent_jobs=1,
        max_queued_jobs=1,
    )
    release = threading.Event()
    first: StudioJobRecord | None = None

    def occupy_slot() -> None:
        """Admit the blocking job after imports but before the child's submission."""
        nonlocal first
        first = manager.submit(
            kind="analysis",
            owner="owner",
            request_id=None,
            task=lambda context: {"released": release.wait(time_limit(10.0))},
        )

    script = """
import threading
from tools.host_limits import time_limit
m=StudioJobManager(root=Path(sys.argv[1]),allowed_kinds=frozenset({'analysis'}),
    default_timeout_seconds=time_limit(30.0),max_concurrent_jobs=1,max_queued_jobs=1)
def hold_thread(context):
    context.write_artifact("started", "child")
    return {"released": threading.Event().wait(time_limit(30.0))}
m.submit(kind='analysis',owner='child',request_id=None,task=hold_thread)
threading.Event().wait(time_limit(30.0))
"""
    try:
        with job_interpreter(
            script, str(tmp_path), before_release=occupy_slot if queued else None
        ) as child:
            deadline = time.monotonic() + time_limit(3.0)
            key = "queued" if queued else "running"
            while manager.status().admission[key] != 1:
                assert child.poll() is None
                assert time.monotonic() < deadline, f"No {key} reservation"
                time.sleep(0.01)
            admitted = manager.list_records(actor="child")
            if queued:
                assert admitted == ()
            else:
                (worker,) = admitted
                while (
                    manager.read_live_artifact_bytes(worker.job_id, "started", offset=0)[0]
                    != b"child"
                ):
                    assert child.poll() is None
                    assert time.monotonic() < deadline, "Reserved thread did not run"
                    time.sleep(0.01)
            assert child.poll() is None
            child.kill()
            child.wait(timeout=time_limit(3.0))
        manager.reconcile()
        release.set()
        recovered = manager.list_records(actor="child")
        assert [job.job_id for job in recovered] == [job.job_id for job in admitted]
        assert [job.status for job in recovered] == ([] if queued else ["interrupted"])
        if first is not None:
            outcome = manager.wait(first.job_id, time_limit(2.0))
            assert outcome.status == "completed" and outcome.result == {"released": True}
        snapshot = manager.status().admission
        assert snapshot["running"] == snapshot["queued"] == 0
        fresh = manager.submit(
            kind="analysis",
            owner="owner",
            request_id=None,
            task=lambda context: {"job": context.job_id},
        )
        accepted = manager.wait(fresh.job_id, time_limit(2.0))
        assert accepted.status == "completed" and accepted.result == {"job": fresh.job_id}
    finally:
        release.set()
        try:
            if first is not None:
                manager.wait(first.job_id, time_limit(2.0))
        finally:
            manager.close()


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
