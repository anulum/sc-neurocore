# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio job process group observation

"""Run one supervisor per interpreter so signal restrictions cannot escape a test."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import suppress
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from types import FrameType

from sc_neurocore.studio.platform.jobs import StudioJobContext, StudioJobManager
from sc_neurocore.studio.platform.jobs_ledger import StudioJobLedger
from sc_neurocore.studio.platform.storage_worker_tree import become_child_subreaper
from tools.host_limits import time_limit


def workload(context: StudioJobContext, payload: Mapping[str, object]) -> dict[str, object]:
    """Publish the PID that must remain observable until the supervisor signals its group."""
    pid = os.getpid()
    if payload["finish"]:
        pid = os.posix_spawn(
            sys.executable, [sys.executable, "-c", "import time; time.sleep(90)"], os.environ
        )
    pending = context.recording_output_path("worker.pid.pending")
    pending.write_text(str(pid), encoding="ascii")
    pending.replace(context.recording_output_path("worker.pid"))
    if not payload["finish"]:
        time.sleep(90)
    return {"answer": 42}


def _live_members(group: int) -> set[int]:
    """Read Linux process state independently of the supervisor's survivor count."""
    members: set[int] = set()
    for entry in Path("/proc").iterdir():
        if not entry.name.isdecimal():
            continue
        try:
            if os.getpgid(int(entry.name)) != group:
                continue
            fields = (entry / "stat").read_bytes().rsplit(b") ", 1)[1].split()
        except (ProcessLookupError, FileNotFoundError):
            continue
        if int(fields[2]) == group and fields[0] not in {b"Z", b"X"}:
            members.add(int(entry.name))
    return members


def _collect(worker: subprocess.Popen[bytes]) -> None:
    """Stop the owned group and collect the worker, guard and adopted descendants."""
    group = worker.pid
    # Keep cleanup independent of procfs. An unreaped child reserves the
    # group ID even when the direct worker has exited and left a descendant.
    with suppress(ChildProcessError, ProcessLookupError):
        os.waitid(os.P_PGID, group, os.WEXITED | os.WNOHANG | os.WNOWAIT)
        os.killpg(group, signal.SIGKILL)
    worker.wait(timeout=time_limit(300))
    deadline = time.monotonic() + time_limit(300)
    while True:
        try:
            pid, _ = os.waitpid(-group, os.WNOHANG)
        except ChildProcessError:
            break
        if not pid:
            assert time.monotonic() < deadline
            time.sleep(0.01)
    assert not _live_members(group)


def observe(root: Path, scenario: str, restricted: bool) -> None:
    """Compare a durable job result with actual worker liveness in a disposable supervisor."""
    become_child_subreaper()
    manager = StudioJobManager(
        root=root, allowed_kinds=frozenset({"compiler"}), default_timeout_seconds=time_limit(120)
    )
    workers: list[subprocess.Popen[bytes]] = []
    denied: list[int] = []
    interrupted = False

    def signal_policy(event: str, args: tuple[object, ...]) -> None:
        """Restrict group delivery in this interpreter while allowing existence probes."""
        if restricted and scenario == "hidden" and event == "os.listdir" and args == ("/proc",):
            raise PermissionError("interpreter denies process enumeration")
        if restricted and event == "os.killpg" and args[1]:
            assert workers and args[0] == workers[0].pid
            assert isinstance(args[1], int)
            denied.append(args[1])
            raise PermissionError("interpreter policy forbids group signals")

    def interrupt_read() -> int:
        """Interrupt just the first SQLite operation so the failure can still be committed."""
        nonlocal interrupted
        if interrupted:
            return 0
        interrupted = True
        return 1

    def observe_launch(frame: FrameType, event: str, value: object) -> None:
        """Retain the actual child and bind the query budget to the supervisor thread."""
        if event == "return" and frame.f_code is subprocess.Popen.__init__.__code__:
            child = frame.f_locals["self"]
            assert os.getpgid(child.pid) == child.pid
            workers.append(child)
            # Only this supervisor thread should observe the subsequent ledger read.
            threading.setprofile(None)
            if scenario != "ledger":
                sys.setprofile(None)
        if workers and event == "call" and frame.f_code is StudioJobLedger.record.__code__:
            if (root / frame.f_locals["job_id"] / "worker.pid").is_file():
                sys.setprofile(None)
                manager._ledger.connection().set_progress_handler(interrupt_read, 1)

    sys.addaudithook(signal_policy)
    threading.setprofile(observe_launch)
    try:
        job = manager.submit_process_task(
            kind="compiler",
            owner="operator",
            request_id=None,
            task_path="tests.studio_job_survivors:workload",
            payload={"finish": scenario == "finish"},
            timeout_seconds=time_limit(8.0 if scenario == "timeout" else 120),
        )
        marker = root / job.job_id / "worker.pid"
        deadline = time.monotonic() + time_limit(300)
        while not marker.exists():
            assert time.monotonic() < deadline, manager.record(job.job_id)
            time.sleep(0.02)
        pid = int(marker.read_text(encoding="ascii"))
        if scenario in {"cancel", "hidden"}:
            manager.cancel(job.job_id)
        result = manager.wait(job.job_id, timeout_seconds=time_limit(300))
        (worker,) = workers
        assert (worker.pid != pid) == (scenario == "finish")
        if scenario == "finish":
            assert worker.returncode == 0
        assert interrupted == (scenario == "ledger")
        assert denied == ([signal.SIGTERM, signal.SIGKILL] if restricted else [])
        assert manager.unreaped_workers == ((job.job_id,) if restricted else ())
        remaining = _live_members(worker.pid)
        if restricted:
            assert pid in remaining
            os.kill(pid, 0)
            if scenario != "hidden":
                assert (
                    result.error
                    and f"{len(remaining)} process(es) may still be running" in result.error
                )
        else:
            assert not remaining
        ledger = StudioJobLedger(root=root)
        try:
            persisted = ledger.record(job.job_id)
            assert persisted == result
        finally:
            ledger.close()
        print(json.dumps(dict(status=result.status, error=result.error, result=result.result)))
    finally:
        restricted = False
        threading.setprofile(None)
        try:
            for worker in workers:
                _collect(worker)
        finally:
            manager.close()


def observe_reap(mode: str) -> None:
    """Check one isolated group with actual signal delivery, denial or descriptor exhaustion."""
    import resource

    from sc_neurocore.studio.platform.jobs_process_state import group_is_gone
    from sc_neurocore.studio.platform.jobs_reaper import reap_process_group

    worker = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True
    )
    group = worker.pid
    attempts: list[int] = []
    limits = resource.getrlimit(resource.RLIMIT_NOFILE)
    active = True

    def policy(event: str, args: tuple[object, ...]) -> None:
        """Log signals for this worker alone and enforce the selected interpreter policy."""
        if active and event == "os.killpg":
            assert args[0] == group and isinstance(args[1], int)
            attempts.append(args[1])
            if mode == "probe" or (mode != "allowed" and args[1]):
                raise PermissionError("interpreter prohibits this group signal")

    try:
        assert group == os.getpgid(group) != os.getpgrp()
        assert _live_members(group) == {group}
        sys.addaudithook(policy)
        if mode == "probe":
            gone = group_is_gone(group)
            assert attempts == [0] and worker.poll() is None
            print(json.dumps({"gone": gone}))
            return
        if mode == "exhausted":
            resource.setrlimit(resource.RLIMIT_NOFILE, (0, limits[1]))
        try:
            report = reap_process_group(
                worker,
                owned_group_id=group,
                terminate_grace_seconds=2.0 if mode == "allowed" else 0.05,
                kill_grace_seconds=0.1,
            )
        finally:
            resource.setrlimit(resource.RLIMIT_NOFILE, limits)
        assert report.group_id == group
        if mode == "allowed":
            assert worker.returncode == -signal.SIGTERM
            assert not _live_members(group)
        else:
            assert worker.poll() is None and _live_members(group) == {group}
        print(
            json.dumps(
                {
                    "pid": group,
                    "report": report.to_public_dict(),
                    "observed": report.survivors,
                    "signals": [n for n in attempts if n],
                }
            )
        )
    finally:
        active = False
        _collect(worker)


def observe_supervisor(mode: str) -> None:
    """Change the real child or descriptor budget after the first successful probe."""
    import resource

    from sc_neurocore.studio.platform.jobs_ledger_supervisor import (
        supervisor_identity,
        supervisor_is_alive,
    )

    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    limits = resource.getrlimit(resource.RLIMIT_NOFILE)
    probes = 0
    reads = 0
    active = True

    def policy(event: str, args: tuple[object, ...]) -> None:
        """Count actual probes and enforce the selected restriction in this interpreter."""
        nonlocal probes, reads
        if not active:
            return
        if event == "os.kill" and args == (child.pid, 0):
            probes += 1
            if mode == "denied" and probes == 2:
                raise PermissionError("interpreter prohibits further probes")
        if event == "open" and args[0] == f"/proc/{child.pid}/stat":
            reads += 1
            assert probes == 1
            if mode in {"gone", "gone-exhausted"}:
                child.kill()
                child.wait(timeout=time_limit(300))
            if mode != "gone":
                resource.setrlimit(resource.RLIMIT_NOFILE, (0, limits[1]))

    try:
        identity = supervisor_identity(child.pid)
        assert supervisor_is_alive(identity) is True
        sys.addaudithook(policy)
        try:
            alive = supervisor_is_alive(identity)
        finally:
            active = False
            resource.setrlimit(resource.RLIMIT_NOFILE, limits)
        assert reads == 1
        print(json.dumps(dict(alive=alive, probes=probes, restored=supervisor_is_alive(identity))))
    finally:
        if child.poll() is None:
            child.kill()
        child.wait(timeout=time_limit(300))


def _register_group(root: Path, group: int) -> None:
    """Admit and register the real leader in a separate supervisor that then exits."""
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
from pathlib import Path
import sys
from sc_neurocore.studio.platform.jobs_ledger import StudioJobLedger
from sc_neurocore.studio.platform.jobs_ledger_supervisor import supervisor_identity
from sc_neurocore.studio.platform.jobs_shared_admission import SharedJobAdmission
from sc_neurocore.studio.platform.jobs_worker_custody import register_worker

ledger = StudioJobLedger(root=Path(sys.argv[1]))
group = int(sys.argv[2])
try:
    admission = SharedJobAdmission(ledger, max_concurrent=1, max_queued=0)
    job_id = "sj_0123456789abcdef"
    admission.admit(job_id=job_id, kind="analysis", actor="owner", workspace="default",
        request_id=None, idempotency_key=None, experiment_sha256=None,
        admission=None, execution_model="process")
    ledger.transition(job_id, "running")
    register_worker(ledger, job_id, ledger.supervisor, supervisor_identity(group), group)
finally:
    ledger.close()
""",
            str(root),
            str(group),
        ],
        check=True,
        timeout=time_limit(600),
    )


def observe_membership(root: Path, mode: str) -> None:
    """Move a worker during the real recovery scan and verify single-slot custody."""
    from sc_neurocore.studio.platform.jobs_admission import StudioJobQueueFull
    from sc_neurocore.studio.platform.jobs_worker_recovery import worker_group_hold_reason

    manager = StudioJobManager(
        root=root,
        allowed_kinds=frozenset({"analysis"}),
        default_timeout_seconds=time_limit(120),
        max_concurrent_jobs=1,
        max_queued_jobs=0,
    )
    sleeper = [sys.executable, "-c", "import time; time.sleep(60)"]
    leader = subprocess.Popen(sleeper, process_group=0)
    children = [leader]
    group = leader.pid
    changed = False
    previous = sys.getprofile()
    try:
        mover = subprocess.Popen(
            [
                sys.executable,
                "-c",
                "import os,sys,time; sys.stdin.readline(); os.setpgid(0,0); time.sleep(60)",
            ],
            process_group=group,
            stdin=subprocess.PIPE,
        )
        children.append(mover)
        _register_group(root, group)
        assert manager._admission.snapshot().running == 1
        leader.terminate()
        if mode == "zombie":
            assert os.waitid(os.P_PID, group, os.WEXITED | os.WNOWAIT) is not None
        else:
            leader.wait(timeout=time_limit(300))
        assert os.getpgid(mover.pid) == group

        def move(frame: FrameType, event: str, func: object) -> None:
            """Change membership immediately after a successful kernel group probe."""
            nonlocal changed
            if (
                event != "c_return"
                or func is not os.killpg
                or frame.f_code is not worker_group_hold_reason.__code__
            ):
                return
            sys.setprofile(previous)
            if mode == "depart":
                mover.terminate()
                mover.wait(timeout=time_limit(300))
                changed = True
                return
            if mode != "gone":
                children.append(subprocess.Popen(sleeper, process_group=group))
            if mode == "zombie":
                mover.terminate()
                mover.wait(timeout=time_limit(300))
                successor = children[-1]
                children.append(subprocess.Popen(sleeper, process_group=group))
                successor.terminate()
                successor.wait(timeout=time_limit(300))
                changed = True
                return
            assert mover.stdin is not None
            mover.stdin.close()
            deadline = time.monotonic() + time_limit(300)
            while os.getpgid(mover.pid) != mover.pid:
                assert time.monotonic() < deadline
                time.sleep(0.01)
            changed = True

        sys.setprofile(move)
        try:
            decisions = manager.reconcile()
        finally:
            sys.setprofile(previous)
        assert changed and len(decisions) == 1 and decisions[0].status == "interrupted"
        retained = manager._admission.snapshot().running
        assert retained == 1, "successful group probe must retain capacity"
        if mode in {"replacement", "zombie"}:
            replacement = children[-1]
            assert _live_members(group) == {replacement.pid}
            manager.reconcile()
            assert manager._admission.snapshot().running == 1
            try:
                manager.submit(kind="analysis", owner="owner", request_id=None, task=lambda ctx: {})
            except StudioJobQueueFull:
                pass
            else:
                raise AssertionError("second job admitted into an occupied slot")
            replacement.terminate()
            replacement.wait(timeout=time_limit(300))
        else:
            assert not _live_members(group)
        if mode == "zombie":
            manager.reconcile()
            assert manager._admission.snapshot().running == 1
            leader.wait(timeout=time_limit(300))
        manager.reconcile()
        assert manager._admission.snapshot().running == 0
        job = manager.submit(
            kind="analysis", owner="owner", request_id=None, task=lambda ctx: {"resumed": True}
        )
        submitted = manager.wait(job.job_id, timeout_seconds=time_limit(300))
        assert submitted.status == "completed" and submitted.result == {"resumed": True}
        print(json.dumps(dict(retained=retained, retry=submitted.status)))
    finally:
        for child in children:
            if child.stdin is not None:
                child.stdin.close()
            if child.poll() is None:
                child.kill()
            child.wait(timeout=time_limit(300))
        manager.close()
