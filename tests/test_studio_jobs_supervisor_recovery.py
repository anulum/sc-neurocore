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

from contextlib import suppress
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from sc_neurocore.studio.platform.jobs_models import StudioJobRejected

from tests.test_studio_jobs_restart_recovery import _manager, _run_child
from tools.host_limits import time_limit


def _exited(child: subprocess.Popen[str]) -> bool:
    """Check for exit while retaining the leader PID until group cleanup."""
    return os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None


def _stop_group(child: subprocess.Popen[str]) -> None:
    """Stop the private group before collecting its leader and close both readers."""
    try:
        if child.returncode is None:
            with suppress(ProcessLookupError):
                os.killpg(child.pid, signal.SIGKILL)
    finally:
        for stream in (child.stdout, child.stderr):
            if stream is not None:
                stream.close()
        child.wait(timeout=time_limit(10))


def test_group_cleanup_outlives_the_leader() -> None:
    """Collect a departed leader and stop the other member holding its output open."""
    # Use a private group in this session so the test can reap both members.
    with subprocess.Popen(
        [sys.executable, "-c", "import sys; sys.stdin.read()"],
        process_group=0,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ) as leader:
        assert leader.stdin and leader.stdout and leader.stderr
        with open(f"/proc/self/fd/{leader.stdout.fileno()}", "wb") as writer:
            member = subprocess.Popen(
                [sys.executable, "-c", f"import time; time.sleep({time_limit(60)})"],
                process_group=leader.pid,
                stdout=writer,
            )
        try:
            leader.stdin.close()
            deadline = time.monotonic() + time_limit(10)
            while not _exited(leader) and time.monotonic() < deadline:
                time.sleep(0.01)
            assert _exited(leader) and member.poll() is None
            _stop_group(leader)
            assert leader.returncode == 0
            assert leader.stdout.closed and leader.stderr.closed
            assert member.wait(timeout=time_limit(5)) == -signal.SIGKILL
        finally:
            if member.poll() is None:
                member.kill()
            member.wait(timeout=time_limit(5))


class TestSupervisorDeath:
    """Recover a durable outcome across a real supervisor exit."""

    @pytest.mark.parametrize("purge", [False, True], ids=["completed", "purged"])
    def test_recovery_retains_a_job_settled_after_its_snapshot(
        self, tmp_path: Path, purge: bool
    ) -> None:
        """A real child completion after snapshot must not break recovery or lose custody.

        When recovery's connection starts its first statement after reading
        the live-row snapshot, the child really completes the job (and another
        thread purges it) before recovery continues.
        """
        root = tmp_path / "jobs"
        child = _run_child(root, "complete_on_signal", wait=False)
        assert isinstance(child, subprocess.Popen)
        try:
            marker = root / "started.json"
            deadline = time.monotonic() + time_limit(10)
            while not marker.exists() and time.monotonic() < deadline:
                assert not _exited(child)
                time.sleep(0.01)
            assert marker.exists()
            job_id = json.loads(marker.read_text())["job_id"]
            manager = _manager(root, reconcile=False)
            statements: list[str] = []
            settled: list[str] = []

            def purge_elsewhere() -> None:
                try:
                    manager.purge_terminal_record(job_id)
                finally:
                    manager._ledger.close()

            def complete_after_snapshot(statement: str) -> None:
                snapshot = "SELECT * FROM jobs WHERE status IN"
                if statements and statements[-1].startswith(snapshot) and not settled:
                    (root / "finish").touch()
                    stdout, stderr = child.communicate(timeout=time_limit(10))
                    assert child.returncode == 0, stderr
                    settled.append(json.loads(stdout)["status"])
                    if purge:
                        other = threading.Thread(target=purge_elsewhere)
                        other.start()
                        other.join(timeout=time_limit(30))
                statements.append(statement)

            connection = manager._ledger.connection()
            connection.set_trace_callback(complete_after_snapshot)
            try:
                decisions = manager.reconcile()
            finally:
                connection.set_trace_callback(None)
            assert settled == ["completed"]
            if purge:
                assert decisions == ()
                assert manager.list_records() == ()
                assert not (root / job_id).exists()
            else:
                assert decisions[0].status == "completed"
                assert manager.record(job_id).result == {"answer": 42}
                assert (
                    manager.read_artifact(job_id, "result.bin").payload
                    == b"completed during recovery"
                )
                assert [item["to_status"] for item in manager.transitions(job_id)] == [
                    "pending",
                    "running",
                    "completed",
                ]
        finally:
            _stop_group(child)

    def test_a_killed_supervisor_leaves_an_interrupted_job_not_a_lost_one(
        self, tmp_path: Path
    ) -> None:
        """Keep partial bytes without publishing a result after forced termination."""
        root = tmp_path / "jobs"
        child = _run_child(root, "abandon", wait=False)
        assert isinstance(child, subprocess.Popen)
        started = root / "started.json"
        try:
            deadline = time.monotonic() + time_limit(90)
            while not started.is_file() and time.monotonic() < deadline:
                assert not _exited(child), "supervisor exited before starting its job"
                time.sleep(0.05)
            assert started.is_file(), "the child never started its job"
            job_id = json.loads(started.read_text())["job_id"]
            partial = root / job_id / "partial.bin"
            while (
                not partial.is_file() or partial.read_bytes() != b"written before the crash"
            ) and time.monotonic() < deadline:
                assert not _exited(child)
                time.sleep(0.01)
            assert partial.read_bytes() == b"written before the crash"
        finally:
            _stop_group(child)
        assert child.returncode == -signal.SIGKILL

        # Restarting reconciles: the job is accounted for, not silently gone
        # and not silently finished.
        manager = _manager(root)
        record = manager.record(job_id)

        assert record.status == "interrupted"
        assert record.result is None
        assert record.error is not None and "did not finish" in record.error
        assert record.finished_at_utc is not None
        decisions = {decision.job_id: decision for decision in manager.last_reconciliation}
        assert decisions[job_id].previous_status == "running"
        assert decisions[job_id].status == "interrupted"

        # The artifact the job wrote before dying is still on disk. Recovery
        # neither deletes that evidence nor promotes it into a manifest the
        # job never committed.
        assert (root / job_id / "partial.bin").read_bytes() == b"written before the crash"
        assert record.artifacts == ()

        # And the interrupted outcome is final: a later claim of success is
        # refused rather than overwriting what happened.
        with pytest.raises(StudioJobRejected, match="cannot move"):
            manager._ledger.transition(job_id, "completed", result={"answer": 42})
