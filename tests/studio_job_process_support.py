# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Readiness and cleanup of registered job processes

"""Observe a Studio process from its committed registration through group cleanup."""

from __future__ import annotations

import os
import signal
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from sc_neurocore.studio.platform.jobs import StudioJobManager, StudioJobRecord
from sc_neurocore.studio.platform.jobs_ledger import StudioJobLedger
from sc_neurocore.studio.platform.jobs_ledger_schema import TERMINAL_STATUSES
from sc_neurocore.studio.platform.jobs_ledger_supervisor import supervisor_identity
from sc_neurocore.studio.platform.jobs_process_state import group_survivors, process_exited
from sc_neurocore.studio.platform.jobs_worker_registration import REGISTRATION_GRANT_SECONDS
from tests.studio_jobs_support import job_interpreter
from tools.host_limits import this_host, time_limit

_SUPERVISOR = """
from tools.host_limits import time_limit
manager = StudioJobManager(
    root=Path(sys.argv[1]), allowed_kinds=frozenset({"analysis"}),
    default_timeout_seconds=float(sys.argv[3]), max_concurrent_jobs=1, max_queued_jobs=0,
)
try:
    job = manager.submit_process_task(
        kind="analysis", owner="child", request_id=None, task_path=sys.argv[2], payload={},
    )
    manager.wait(job.job_id, timeout_seconds=float(sys.argv[3]) + time_limit(30.0))
finally:
    manager.close()
"""


@dataclass(frozen=True, slots=True)
class RegisteredWorker:
    """A worker identified by the supervisor's entry in the real ledger.

    Attributes
    ----------
    supervisor : subprocess.Popen
        The child interpreter that owns the job.
    group : int
        Process group led by the admitted worker.
    identity : str
        Generation recorded before the worker received permission to run.
    marker : Path
        Expected location of the PID published by this job's task.
    """

    supervisor: subprocess.Popen[bytes]
    group: int
    identity: str
    marker: Path

    def require_leader(self) -> None:
        """Refuse a signal if the group is unrelated or the worker generation changed."""
        if self.group <= 1 or self.group == os.getpgrp() or os.getpgid(self.group) != self.group:
            raise AssertionError("Worker is not an independent group leader")
        if self.identity.endswith(":0") or supervisor_identity(self.group) != self.identity:
            raise AssertionError("Worker generation is unknown or changed")


def _registration(ledger: StudioJobLedger, child: subprocess.Popen[bytes]) -> RegisteredWorker:
    """Identify the exact worker from its parent's admission, before task imports."""
    deadline = time.monotonic() + REGISTRATION_GRANT_SECONDS
    owner = supervisor_identity(child.pid)
    while True:
        row = (
            ledger.connection()
            .execute(
                "SELECT job_id, group_id, worker_identity FROM job_workers WHERE supervisor=?",
                (owner,),
            )
            .fetchone()
        )
        if row is not None:
            marker = ledger.path.parent / row["job_id"] / "worker.pid"
            worker = RegisteredWorker(
                child, int(row["group_id"]), str(row["worker_identity"]), marker
            )
            worker.require_leader()
            return worker
        assert child.poll() is None, "Supervisor exited before registering its worker"
        assert time.monotonic() < deadline, "Supervisor did not register its worker"
        time.sleep(0.01)


@contextmanager
def supervised_worker(
    ledger: StudioJobLedger, task: str, *, timeout_seconds: float
) -> Iterator[RegisteredWorker]:
    """Start a real supervisor and wait for the registered task to publish its PID.

    Parameters
    ----------
    ledger : StudioJobLedger
        Independent observer of the job root. It performs no reconciliation.
    task : str
        Import path of the process task that announces readiness.
    timeout_seconds : float
        Supervisor's job limit, including worker startup.

    Yields
    ------
    RegisteredWorker
        Live task with a PID that agrees with its registration. Teardown
        uses the registered generation even if the marker never arrives.
    """
    root = ledger.path.parent
    with job_interpreter(_SUPERVISOR, str(root), task, str(timeout_seconds)) as child:
        worker = _registration(ledger, child)
        try:
            # The second interpreter still has to import the task. The job
            # limit remains in force, independently of this hang detector.
            deadline = time.monotonic() + time_limit(120.0)
            while not worker.marker.is_file():
                assert child.poll() is None, "Supervisor exited before the task published its PID"
                assert time.monotonic() < deadline, "Registered worker did not publish its PID"
                time.sleep(0.01)
            assert list(root.glob("sj_*/worker.pid")) == [worker.marker]
            assert int(worker.marker.read_text()) == worker.group
            worker.require_leader()
            yield worker
        finally:
            if child.poll() is None:
                child.kill()
            child.wait(timeout=time_limit(3.0))
            try:
                worker.require_leader()
                os.killpg(worker.group, signal.SIGKILL)
            except ProcessLookupError:
                pass
            deadline = time.monotonic() + time_limit(3.0)
            while group_survivors(worker.group) and time.monotonic() < deadline:
                time.sleep(0.01)
            assert not group_survivors(worker.group), "Test worker group survived cleanup"


def wait_for_descendant_job(
    manager: StudioJobManager, job_id: str, timeout_seconds: float
) -> StudioJobRecord:
    """Time the direct worker from its group marker, including reaping in the outer wait.

    The worker has five seconds on an idle host. Its descendant may still be
    alive while the supervisor tries to reap it. Both deadlines use the
    same host pressure and start when the group marker arrives.

    Parameters
    ----------
    manager : StudioJobManager
        Supervisor of the real process and its descendants.
    job_id : str
        Job whose first action publishes the worker's process group.
    timeout_seconds : float
        Reference seconds for direct exit and supervisor cleanup after startup.

    Returns
    -------
    StudioJobRecord
        Durable outcome, including failures before the worker started.

    Raises
    ------
    TimeoutError
        The worker stalled before its marker or failed to exit after publishing it.
    """
    deadline = time.monotonic() + time_limit(120.0)
    while True:
        marker, _ = manager.read_live_artifact_bytes(job_id, "group.pid", offset=0)
        if marker.isdigit():
            break
        record = manager.record(job_id)
        if record.status in TERMINAL_STATUSES:
            return record
        if time.monotonic() >= deadline:
            manager.cancel(job_id)
            raise TimeoutError(f"{job_id} did not publish its group")
        time.sleep(0.05)
    started = time.monotonic()
    host = this_host()
    total = time_limit(timeout_seconds, host=host)
    exit_limit = min(total, time_limit(5.0, host=host))
    worker = int(marker)
    while not process_exited(worker):
        if time.monotonic() - started >= exit_limit:
            manager.cancel(job_id)
            raise TimeoutError(f"Worker {worker} did not exit after publishing its group")
        time.sleep(0.01)
    return manager.wait(job_id, max(0.0, total - (time.monotonic() - started)))
