# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio job cancellation against a job that already stopped

"""Cancelling a job that has already stopped, including in the race window.

``cancel`` reads the job's status and then writes the transition, and the read
is outside the ledger transaction. Under load a run reaches a terminal state in
that gap, the ledger refuses ``cancelled -> cancelling``, and the refusal
reached the operator as a server error for pressing Stop on a run that had just
finished. Observed in a loaded slice run as
``Studio job sj_94b53edeb87d968a cannot move from 'cancelled' to 'cancelling'``.

The race is made deterministic by the ledger connection's own statement trace:
the real job is released and completes between the pre-check read and the
transition write. The ledger, the transition and the manager are the production
ones.
"""

from __future__ import annotations

from pathlib import Path
import threading
import time

import pytest

from sc_neurocore.studio.platform.jobs import (
    StudioJobContext,
    StudioJobManager,
    StudioJobRecord,
    StudioJobRejected,
)
from tools.host_limits import time_limit


@pytest.fixture
def manager(tmp_path: Path) -> StudioJobManager:
    """Create a manager with a test-local job ledger."""
    return StudioJobManager(
        root=tmp_path / "jobs",
        allowed_kinds=frozenset({"compiler"}),
        default_timeout_seconds=time_limit(120),
    )


def _finished_job(manager: StudioJobManager) -> StudioJobRecord:
    """Submit and complete one job, returning its terminal record."""

    def task(context: StudioJobContext) -> dict[str, object]:
        return {"done": True}

    submitted = manager.submit(kind="compiler", owner="test", request_id=None, task=task)
    return manager.wait(submitted.job_id, timeout_seconds=time_limit(300))


class TestCancellingAJobThatAlreadyStopped:
    """Check cancellation across terminal transitions and unknown job identifiers."""

    def test_a_terminal_job_is_returned_rather_than_transitioned(
        self, manager: StudioJobManager
    ) -> None:
        """Return the completed record when cancellation arrives after the worker stops."""
        finished = _finished_job(manager)
        assert finished.status == "completed"

        cancelled = manager.cancel(finished.job_id)

        assert cancelled.status == "completed"

    def test_a_job_that_stops_inside_the_race_window_is_still_a_no_op(
        self, manager: StudioJobManager
    ) -> None:
        """The pre-check sees a live job; the ledger sees a finished one.

        When cancel's connection starts the transition, right after its status
        read, the real job is released and its supervisor commits completion
        on another connection first.
        """
        release, started = threading.Event(), threading.Event()

        def task(context: StudioJobContext) -> dict[str, object]:
            started.set()
            release.wait(time_limit(300))
            return {"done": True}

        submitted = manager.submit(kind="compiler", owner="test", request_id=None, task=task)
        assert started.wait(time_limit(300))
        statements: list[str] = []

        def finish_before_write(statement: str) -> None:
            read = statements and statements[-1].startswith("SELECT * FROM jobs WHERE job_id")
            if read and statement == "BEGIN IMMEDIATE" and not release.is_set():
                release.set()
                assert manager._done_events[submitted.job_id].wait(time_limit(300))
            statements.append(statement)

        connection = manager._ledger.connection()
        connection.set_trace_callback(finish_before_write)
        try:
            cancelled = manager.cancel(submitted.job_id)
        finally:
            connection.set_trace_callback(None)

        assert release.is_set()
        assert cancelled.status == "completed"

    def test_a_live_process_job_records_the_request_before_its_supervisor_stops_it(
        self, manager: StudioJobManager
    ) -> None:
        """Stop on a running job answers ``cancelling`` however fast the supervisor is.

        When the local stop event was delivered before the ledger write, the
        supervisor could reap the worker and commit ``running -> cancelled``
        first, so Stop answered ``cancelled`` and the history lacked the
        request. Here cancel's connection holds for two seconds right before
        its transition, long enough for any supervisor already told to stop.
        """
        job_timeout = time_limit(300)
        deadline = time.monotonic() + job_timeout
        submitted = manager.submit_process_task(
            kind="compiler",
            owner="test",
            request_id=None,
            task_path="tests.studio_job_tasks:peer_cancel_process_task",
            payload={},
            timeout_seconds=job_timeout,
        )
        # Startup includes importing the task. Fail on an early exit or on
        # the job deadline, before starting the two-second cancellation race.
        marker = manager.root / submitted.job_id / "worker.pid"
        done = manager._done_events[submitted.job_id]
        while not marker.is_file():
            ended = done.wait(0.01)  # expires: asks again whether the number is there
            assert not ended, manager.record(submitted.job_id)
            assert time.monotonic() < deadline, "Worker never published its PID"
        registration = (
            manager._ledger.connection()
            .execute("SELECT group_id FROM job_workers WHERE job_id=?", (submitted.job_id,))
            .fetchone()
        )
        assert registration is not None and int(marker.read_text()) == registration["group_id"]
        assert manager.record(submitted.job_id).status == "running"
        statements: list[str] = []
        stopped_before_write: list[bool] = []

        def hold_before_write(statement: str) -> None:
            read = statements and statements[-1].startswith("SELECT * FROM jobs WHERE job_id")
            if read and statement == "BEGIN IMMEDIATE" and not stopped_before_write:
                stopped_before_write.append(done.wait(2.0))  # expires: no stop may come yet
            statements.append(statement)

        connection = manager._ledger.connection()
        connection.set_trace_callback(hold_before_write)
        try:
            answered = manager.cancel(submitted.job_id)
        finally:
            connection.set_trace_callback(None)

        assert stopped_before_write == [False]
        assert answered.status == "cancelling"
        assert manager.wait(submitted.job_id, timeout_seconds=time_limit(300)).status == "cancelled"
        history = [
            (row["from_status"], row["to_status"]) for row in manager.transitions(submitted.job_id)
        ]
        assert history[-2:] == [("running", "cancelling"), ("cancelling", "cancelled")]

    def test_a_refusal_that_is_not_the_race_still_propagates(
        self, manager: StudioJobManager
    ) -> None:
        """Swallowing every refusal would hide a real ledger inconsistency.

        A job whose outcome is ``unknown`` cannot move to ``cancelling``; that
        refusal is not a job that just stopped.
        """
        job_id = "sj_00000000000000aa"
        manager._admission.admit(
            job_id=job_id,
            kind="compiler",
            actor="test",
            workspace="default",
            request_id=None,
            idempotency_key=None,
            experiment_sha256=None,
            admission=None,
            execution_model="thread",
        )
        manager._ledger.transition(job_id, "unknown")

        with pytest.raises(StudioJobRejected, match="cannot move from 'unknown'"):
            manager.cancel(job_id)

    def test_cancelling_twice_is_a_no_op_the_second_time(self, manager: StudioJobManager) -> None:
        """Preserve the completed status across two consecutive cancellation requests."""

        def task(context: StudioJobContext) -> dict[str, object]:
            return {"done": True}

        submitted = manager.submit(kind="compiler", owner="test", request_id=None, task=task)
        manager.wait(submitted.job_id, timeout_seconds=time_limit(300))

        first = manager.cancel(submitted.job_id)
        second = manager.cancel(submitted.job_id)

        assert first.status == second.status == "completed"

    def test_an_unknown_job_is_still_a_key_error(self, manager: StudioJobManager) -> None:
        """Raise KeyError when the ledger has no entry for the requested job."""
        with pytest.raises(KeyError):
            manager.cancel("sj_0000000000000000")
