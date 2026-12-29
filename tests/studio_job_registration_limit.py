# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio worker registration under a process limit

"""Exercise worker startup in disposable interpreters with real resource limits."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import FrameType

from sc_neurocore.studio.platform.jobs import StudioJobContext, StudioJobManager
from sc_neurocore.studio.platform.jobs_ledger import StudioJobLedger
from tools.host_limits import time_limit

REGISTRATION_LIMIT = """
import json
import os
import resource
import signal
import subprocess
import sys
import threading
from pathlib import Path

from sc_neurocore.studio.platform.jobs import StudioJobManager
from tools.host_limits import time_limit

manager = StudioJobManager(root=Path(sys.argv[1]), allowed_kinds=frozenset({"compiler"}),
                           default_timeout_seconds=time_limit(120))
restricted = sys.argv[2] == "restricted"
children = []
denied = []
budget = resource.getrlimit(resource.RLIMIT_NPROC)

def individual_signals_only(event, args):
    # Interpreter policy permits observation and individual cleanup but no
    # group delivery. The worker must still exist when the manager reports it.
    if event == "os.killpg" and args[1]:
        denied.append((args[0], args[1]))
        raise PermissionError("group signals disabled by interpreter policy")

def limit_after_launch(frame, event, value):
    if event != "return" or frame.f_code is not subprocess.Popen.__init__.__code__:
        return
    child = frame.f_locals["self"]
    if child.pid is None or os.getpgid(child.pid) != child.pid:
        return
    children.append(child)
    sys.setprofile(None)
    if restricted:
        # Hold the child before closing the grant pipe can make it exit on EOF.
        os.kill(child.pid, signal.SIGSTOP)
        pid, status = os.waitpid(child.pid, os.WUNTRACED)
        assert pid == child.pid and os.WIFSTOPPED(status)
    resource.setrlimit(resource.RLIMIT_NPROC, (0, budget[1]))

if restricted:
    sys.addaudithook(individual_signals_only)
threading.setprofile(limit_after_launch)
try:
    job = manager.submit_process_task(kind="compiler", owner="operator", request_id=None,
        task_path="tests.studio_job_tasks:process_sleep_task", payload={"seconds": 10.0})
    record = manager.wait(job.job_id, timeout_seconds=time_limit(300))
    child, = children
    assert child.stdin is not None and child.stdin.closed
    assert denied == ([(child.pid, signal.SIGTERM), (child.pid, signal.SIGKILL)] if restricted else [])
    if restricted:
        os.kill(child.pid, 0)
    print(json.dumps(dict(status=record.status, error=record.error, alive=child.poll() is None)))
finally:
    threading.setprofile(None)
    resource.setrlimit(resource.RLIMIT_NPROC, budget)
    for child in children:
        if child.poll() is None:
            child.kill()
        child.wait(timeout=time_limit(300))
"""


def startup(root: Path, mode: str) -> None:
    """Check durable failures and reuse the sole slot after a worker launch problem."""
    import resource

    manager = StudioJobManager(
        root=root,
        allowed_kinds=frozenset({"analysis", "compiler"}),
        default_timeout_seconds=time_limit(120),
        max_concurrent_jobs=1,
        max_queued_jobs=0,
    )
    limits = resource.getrlimit(resource.RLIMIT_NPROC)
    entered = threading.Event()
    stopped = threading.Event()
    launched = threading.Event()
    target = subprocess.Popen.__init__ if mode == "process" else threading.Thread.start
    limited = mode in {"thread", "process"}

    def observe(frame: FrameType, event: str, value: object) -> None:
        """Apply the kernel limit at launch or write a real start record on return."""
        if frame.f_code is not target.__code__:
            return
        if event == "call":
            threading.setprofile(None)
            if limited:
                sys.setprofile(None)
                resource.setrlimit(resource.RLIMIT_NPROC, (0, limits[1]))
                launched.set()
        elif event == "return":
            sys.setprofile(None)
            assert entered.wait(time_limit(300))
            launched.set()
            with open("/dev/full", "wb", buffering=0) as trace:
                trace.write(f"started {frame.f_locals['self'].ident}".encode("ascii"))

    def work(context: StudioJobContext) -> dict[str, object]:
        """Acknowledge the supervisor's stop request through either supported path."""
        entered.set()
        deadline = time.monotonic() + time_limit(300)
        while not context.cancelled and time.monotonic() < deadline:
            time.sleep(0.01)
        assert context.cancelled
        stopped.set()
        if mode == "check":
            context.check_cancelled()
        return {"stopped": True}

    def process_job() -> str:
        """Start the same artifact-producing task before and after restoring capacity."""
        return manager.submit_process_task(
            kind="compiler",
            owner="operator",
            request_id=None,
            task_path="tests.studio_job_tasks:process_echo_task",
            payload={"model": "lif"},
        ).job_id

    try:
        threading.setprofile(observe)
        try:
            if mode == "process":
                job_id = process_job()
            else:
                job_id = manager.submit(
                    kind="analysis", owner="operator", request_id=None, task=work
                ).job_id
            record = manager.wait(job_id, timeout_seconds=time_limit(300))
        finally:
            threading.setprofile(None)
            resource.setrlimit(resource.RLIMIT_NPROC, limits)
        assert launched.is_set()
        assert entered.is_set() == stopped.is_set() == (not limited)
        assert record.result is None and record.finished_at_utc is not None
        assert manager.status().active_count == 0 and not manager.unreaped_workers
        expected: dict[str, object]
        if mode == "process":
            retry_id = process_job()
            expected = {"payload": {"model": "lif"}, "worker_job_id": retry_id}
        else:
            retry_id = manager.submit(
                kind="analysis",
                owner="operator",
                request_id=None,
                task=lambda context: {"restored": True},
            ).job_id
            expected = {"restored": True}
        retry = manager.wait(retry_id, timeout_seconds=time_limit(300))
        assert retry.status == "completed" and retry.result == expected
        if mode == "process":
            assert (
                manager.read_artifact(retry_id, "reports/process-result.txt").payload
                == b"process ok"
            )
        ledger = StudioJobLedger(root=root)
        try:
            assert ledger.record(job_id) == record
            assert ledger.record(retry_id) == retry
        finally:
            ledger.close()
        print(
            json.dumps(
                dict(
                    status=record.status,
                    error=record.error,
                    public=record.to_public_dict()["error"],
                )
            )
        )
    finally:
        manager.close()
