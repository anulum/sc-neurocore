# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio job custody across restarts

"""Custody has to survive the process, so these tests kill real processes.

Each case uses a separate interpreter over one shared job root. The point is
never that a status string changed — it is that a restarted Studio tells the
truth about work it cannot account for, instead of losing it or claiming it
finished.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from sc_neurocore.studio.platform.jobs import StudioJobManager
from sc_neurocore.studio.platform.jobs_context import StudioJobContext
from tools.host_limits import time_limit

REPO_ROOT = Path(__file__).resolve().parents[1]

_CHILD = """
import json, sys, time
from pathlib import Path
from sc_neurocore.studio.platform.jobs import StudioJobManager

root = Path(sys.argv[1])
mode = sys.argv[2]
limit = float(sys.argv[3])
manager = StudioJobManager(
    root=root, allowed_kinds=frozenset({"analysis"}), default_timeout_seconds=2 * limit
)


def announce(job_id):
    # The parent waits for the name of this file. A rename shows it with its content.
    part = root / "started.part"
    part.write_text(json.dumps({"job_id": job_id}))
    part.replace(root / "started.json")


if mode == "complete":
    record = manager.submit(
        kind="analysis",
        owner="alice",
        request_id="req-1",
        task=lambda context: {"answer": 42},
        idempotency_key="key-1",
        experiment_sha256="a" * 64,
    )
    done = manager.wait(record.job_id, limit)
    print(json.dumps({"job_id": done.job_id, "status": done.status}))
elif mode == "complete_on_signal":
    def after_signal(context):
        announce(context.job_id)
        deadline = time.monotonic() + limit / 2
        while not (root / "finish").exists():
            if time.monotonic() >= deadline:
                raise TimeoutError("parent did not release job")
            time.sleep(0.01)
        context.write_artifact("result.bin", b"completed during recovery")
        return {"answer": 42}
    record = manager.submit(kind="analysis", owner="alice", request_id=None, task=after_signal)
    done = manager.wait(record.job_id, limit)
    print(json.dumps({"job_id": done.job_id, "status": done.status}))
elif mode == "abandon":
    def forever(context):
        # The artifact reaches disk; its manifest never reaches the ledger,
        # because this process is killed before the terminal transition.
        context.write_artifact("partial.bin", b"written before the crash")
        while True:
            time.sleep(0.05)

    record = manager.submit(
        kind="analysis", owner="alice", request_id="req-2", task=forever
    )
    while manager.record(record.job_id).status != "running":
        time.sleep(0.02)
    announce(record.job_id)
    time.sleep(3600)
"""


def _run_child(
    root: Path, mode: str, *, wait: bool = True
) -> subprocess.CompletedProcess[str] | subprocess.Popen[str]:
    """Run one child interpreter over the shared job root."""
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(REPO_ROOT / "src")
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    command = [sys.executable, "-c", _CHILD, str(root), mode, str(time_limit(60))]
    if wait:
        return subprocess.run(
            command,
            capture_output=True,
            text=True,
            env=environment,
            timeout=time_limit(600),
            check=False,
        )
    return subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=environment,
        start_new_session=True,
    )


def _manager(
    root: Path, *, clock: Callable[[], datetime] | None = None, reconcile: bool = True
) -> StudioJobManager:
    """Open a manager over the shared root, reconciling on construction unless told otherwise."""
    return StudioJobManager(
        root=root,
        allowed_kinds=frozenset({"analysis"}),
        default_timeout_seconds=time_limit(30),
        clock=clock,
        reconcile=reconcile,
    )


class TestTwoProcessesShareOneRoot:
    """Two managers, or two interpreters, over one job root agree about its jobs."""

    @pytest.mark.parametrize("observer", ["same-manager", "second-manager"])
    @pytest.mark.parametrize("expired", [False, True], ids=["fresh-lease", "expired-lease"])
    def test_recovery_preserves_a_job_running_in_this_process(
        self, tmp_path: Path, observer: str, expired: bool
    ) -> None:
        """Recovery must not invent supervisor death while a real task is running."""
        root = tmp_path / "jobs"
        moment = [datetime.now(timezone.utc)]
        manager = _manager(root, clock=lambda: moment[0])
        started = threading.Event()
        release = threading.Event()

        def task(context: StudioJobContext) -> dict[str, object]:
            started.set()
            if not release.wait(time_limit(10)):
                raise TimeoutError("test did not release the job")
            context.write_artifact("result.txt", b"completed after recovery")
            return {"answer": 42}

        record = manager.submit(kind="analysis", owner="alice", request_id=None, task=task)
        try:
            assert started.wait(time_limit(5))
            if expired:
                moment[0] += timedelta(seconds=120)
            if observer == "same-manager":
                decisions = manager.reconcile()
                reader = manager
            else:
                reader = _manager(root, clock=lambda: moment[0])
                decisions = reader.last_reconciliation
            assert reader.record(record.job_id).status == "running"
            assert [item.status for item in decisions] == ["running"]
            assert reader.status().recovery[0]["status"] == "running"
        finally:
            release.set()
            settled = manager.wait(record.job_id, time_limit(5))
        assert settled.status == "completed"
        assert settled.result == {"answer": 42}
        assert (root / record.job_id / "result.txt").read_bytes() == b"completed after recovery"
        assert [item["to_status"] for item in reader.transitions(record.job_id)] == [
            "pending",
            "running",
            "completed",
        ]

    def test_a_second_process_reads_a_job_the_first_completed(self, tmp_path: Path) -> None:
        """The result, the experiment and the transitions outlive the first interpreter."""
        root = tmp_path / "jobs"
        completed = _run_child(root, "complete")
        assert isinstance(completed, subprocess.CompletedProcess)
        assert completed.returncode == 0, completed.stderr
        reported = json.loads(completed.stdout)
        assert reported["status"] == "completed"

        # A different interpreter, after the first one exited.
        manager = _manager(root)
        record = manager.wait(reported["job_id"], timeout_seconds=time_limit(60))

        assert record.status == "completed"
        assert record.result == {"answer": 42}
        assert record.experiment_sha256 == "a" * 64
        assert [entry["to_status"] for entry in manager.transitions(record.job_id)] == [
            "pending",
            "running",
            "completed",
        ]

    def test_a_restarted_process_does_not_rerun_an_admitted_request(self, tmp_path: Path) -> None:
        """The key of a finished request returns its job, and the new task never runs."""
        root = tmp_path / "jobs"
        first = _run_child(root, "complete")
        assert isinstance(first, subprocess.CompletedProcess)
        assert first.returncode == 0, first.stderr
        original = json.loads(first.stdout)["job_id"]

        manager = _manager(root)
        resubmitted = manager.submit(
            kind="analysis",
            owner="alice",
            request_id="req-1",
            task=lambda context: {"answer": 0},
            idempotency_key="key-1",
        )

        assert resubmitted.job_id == original
        assert resubmitted.result == {"answer": 42}
        assert len(manager.list_records()) == 1

    @pytest.mark.parametrize("observer", ["same-manager", "second-manager"])
    def test_wait_deadline_returns_live_record_without_cancelling_work(
        self, tmp_path: Path, observer: str
    ) -> None:
        """A wait timeout is observation, not a job timeout or cancellation request."""
        root = tmp_path / "jobs"
        manager = _manager(root)
        started = threading.Event()
        release = threading.Event()

        def task(context: StudioJobContext) -> dict[str, object]:
            started.set()
            if not release.wait(time_limit(5)):
                raise TimeoutError("test did not release the job")
            context.check_cancelled()
            return {"answer": 42}

        submitted = manager.submit(kind="analysis", owner="alice", request_id=None, task=task)
        try:
            assert started.wait(time_limit(2))
            reader = manager if observer == "same-manager" else _manager(root)
            observed = reader.wait(
                submitted.job_id,
                timeout_seconds=0.02,  # expires: the job waits for its release
            )
            assert observed.status == "running"
            assert observed.finished_at_utc is None
            assert observed.result is None
            unwaited = reader.wait(submitted.job_id, timeout_seconds=0.0)  # expires: it only reads
            assert unwaited == observed
            unwaited = reader.wait(submitted.job_id, timeout_seconds=-1.0)  # expires: it only reads
            assert unwaited == observed
            timer = threading.Timer(0.05, release.set)
            timer.start()
            try:
                done = reader.wait(submitted.job_id, timeout_seconds=time_limit(5))
                assert done.status == "completed"
            finally:
                timer.join(timeout=time_limit(1))
        finally:
            release.set()
            settled = manager.wait(submitted.job_id, timeout_seconds=time_limit(5))
        assert settled.status == "completed"
        assert reader.wait(submitted.job_id) == settled
        unwaited = reader.wait(submitted.job_id, timeout_seconds=0.0)  # expires: it only reads
        assert unwaited == settled
        assert [row["to_status"] for row in reader.transitions(submitted.job_id)] == [
            "pending",
            "running",
            "completed",
        ]

    @pytest.mark.parametrize("timeout", [float("nan"), float("inf"), float("-inf")])
    def test_wait_rejects_nonfinite_deadlines(self, tmp_path: Path, timeout: float) -> None:
        """Invalid observation deadlines fail explicitly rather than wait forever."""
        manager = _manager(tmp_path / "jobs")
        with pytest.raises(ValueError, match="finite"):
            manager.wait("sj_absent", timeout_seconds=timeout)

    def test_wait_refuses_an_absent_record(self, tmp_path: Path) -> None:
        """Missing durable jobs still raise KeyError instead of appearing complete."""
        manager = _manager(tmp_path / "jobs")
        with pytest.raises(KeyError):
            manager.wait("sj_absent", timeout_seconds=0.0)  # expires: this wait only reads
