# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Event worker cancellation and timeout

"""Stop actual event training without losing its full declared input or custody."""

import threading
import time
from typing import Literal

import pytest

from sc_neurocore.studio.platform.jobs_ledger import StudioJobLedger
from sc_neurocore.studio.platform.jobs_models import StudioJobRecord
from sc_neurocore.studio.platform.jobs_worker_recovery import worker_group_stopped
from sc_neurocore.studio.platform.storage_isolated_jobs import IsolatedJobManager
from sc_neurocore.studio.platform.training_process import TRAINING_PROCESS_TASK
from tests.studio_storage_generation_runs import authority as authority
from tests.studio_storage_generation_runs import ledger as ledger
from tests.studio_storage_generation_support import Authority
from tests.test_studio_storage_event_training import base as base
from tests.test_studio_storage_event_training import launcher as launcher
from tests.test_studio_storage_event_training import event_config as event_config
from tests.test_studio_storage_isolated_jobs import JOB_SECONDS
from tests.test_studio_storage_isolated_jobs import manager as manager
from tests.test_studio_storage_isolated_jobs import request_on
from tools.host_limits import time_limit

#: Execution limit of the timeout case, in seconds. It starts when the generation supervisor
#: begins to watch the granted worker, so it also covers the worker's start-up and imports.
#: Those take under 4 s on hosted runners (the whole cancel case took 3.2-4.1 s in every Python
#: lane of CI run 44278946068) but up to about a minute on a host at load 50 (ML350, 2026-11-18).
#: So the case does not depend on them: the storage authority is slow with the answer to the
#: first heartbeat until the worker is training, and the supervisor, which waits for that
#: answer, can find the limit reached only after it.
TIMEOUT_CASE_SECONDS = 2.0  # expires: the case whose limit is reached
#: How long the worker may take to its first training event.
FIRST_EVENT_SECONDS = time_limit(300)


def exercise_event_stop(
    manager: IsolatedJobManager,
    ledger: StudioJobLedger,
    authority: Authority,
    event_config: dict[str, object],
    mode: Literal["cancel", "timeout"],
    *,
    timeout_seconds: float = TIMEOUT_CASE_SECONDS,
) -> StudioJobRecord:
    """Stop a running worker and resolve a lost finish reply through real sockets.

    The authority applies the first finish before its reply is lost, so ``wait`` can return on
    the terminal record before the supervising generation repeats the finish; the finishes are
    counted only after the repeat has arrived.

    Parameters
    ----------
    manager, ledger, authority :
        Actual independently bounded API, SQLite and storage handler collaborators.
    event_config :
        Complete resolved event input, retained through the stop and replay.
    mode :
        Explicit cancellation or expiration of the worker's execution deadline.
    timeout_seconds :
        Execution budget for the timeout case, which lapses in real time; the manager's
        exchange limit must then exceed the time to the first training event, because the
        authority answers no heartbeat before it. Cancellation keeps the shared limit of a job.

    Returns
    -------
    StudioJobRecord
        Terminal record after confirmed group stop and identical replay.
    """
    config = {**event_config, "epochs": 10000}
    authority.lose["finish"] = 1
    training = threading.Event()

    def slow_until_training(operation: str) -> None:
        """Keep the supervisor waiting for its heartbeat until the worker trains."""
        if operation == "heartbeat":
            assert training.wait(2 * FIRST_EVENT_SECONDS)

    if mode == "timeout":
        authority.arriving = slow_until_training
    with request_on("/api/training/start"):
        submitted = manager.submit_process_task(
            kind="training",
            owner="studio-training",
            request_id="event-stop",
            idempotency_key="event-stop-replay",
            task_path=TRAINING_PROCESS_TASK,
            payload=config,
            training_config=config,
            timeout_seconds=timeout_seconds if mode == "timeout" else JOB_SECONDS,
        )
    deadline = time.monotonic() + FIRST_EVENT_SECONDS
    with request_on("/api/studio/jobs", "GET"):
        while True:
            data, offset = manager.read_live_artifact_bytes(
                submitted.job_id, "training/events.jsonl", offset=0
            )
            if data:
                assert offset == len(data)
                break
            assert time.monotonic() < deadline
            status = manager.record(submitted.job_id).status
            assert status in {"pending", "running"}, (
                f"the job was {status} before its first training event "
                f"(mode {mode}; the timeout case's limit is {timeout_seconds:g} s)"
            )
            time.sleep(0.05)
        assert manager.record(submitted.job_id).status == "running"
    worker = (
        ledger.connection()
        .execute(
            "SELECT worker_identity,boot_id,group_id FROM job_workers WHERE job_id=?",
            (submitted.job_id,),
        )
        .fetchone()
    )
    assert worker is not None
    assert not worker_group_stopped(str(worker[0]), str(worker[1]), int(worker[2]))
    training.set()
    with request_on("/api/training/stop"):
        if mode == "cancel":
            assert manager.cancel(submitted.job_id).status == "cancelling"
        finished = manager.wait(submitted.job_id, timeout_seconds=time_limit(300))
    assert finished.status == ("cancelled" if mode == "cancel" else "timed_out"), finished.error
    assert finished.training_config == config
    assert worker_group_stopped(str(worker[0]), str(worker[1]), int(worker[2]))
    # The authority applied the first finish and dropped its reply, so the record was terminal
    # before the supervising generation sent the identical repeat: wait for that repeat.
    deadline = time.monotonic() + time_limit(300)
    while authority.seen.count("finish") < 2:
        assert time.monotonic() < deadline, "the finish whose reply was lost was not repeated"
        time.sleep(0.05)
    assert authority.seen.count("finish") == 2
    assert manager.generation_failures == {}
    with request_on("/api/studio/jobs/status", "GET"):
        assert manager.unreaped_workers == ()
        assert manager.status().active_count == 0
    with request_on("/api/studio/jobs", "GET"):
        assert manager.record(submitted.job_id) == finished
        assert manager.list_records() == (finished,)
    with request_on("/api/training/start"):
        replayed = manager.submit_process_task(
            kind="training",
            owner="studio-training",
            request_id="event-stop",
            idempotency_key="event-stop-replay",
            task_path=TRAINING_PROCESS_TASK,
            payload=config,
            training_config=config,
            timeout_seconds=timeout_seconds if mode == "timeout" else JOB_SECONDS,
        )
    assert replayed == finished
    assert ledger.list_records() == (finished,)
    assert authority.seen.count("finish") == 2
    return finished


@pytest.mark.parametrize(
    ("mode", "manager"),
    [
        pytest.param("cancel", 10.0, id="cancel"),
        pytest.param("timeout", 2 * FIRST_EVENT_SECONDS, id="timeout"),
    ],
    indirect=["manager"],
)
def test_actual_event_stop_retains_complete_snapshot_and_proves_group_reaped(
    manager: IsolatedJobManager,
    ledger: StudioJobLedger,
    authority: Authority,
    event_config: dict[str, object],
    mode: Literal["cancel", "timeout"],
) -> None:
    """Terminal stop, identical retry and lost reply retain one durable event job.

    In the timeout case the storage authority is slow until the worker is training, so a slow
    start cannot expire the job before its first event.

    Parameters
    ----------
    manager, ledger, authority, event_config :
        The collaborators of :func:`exercise_event_stop`.
    mode :
        Explicit cancellation or expiration of the worker's execution deadline.
    """
    exercise_event_stop(manager, ledger, authority, event_config, mode)


def test_a_late_repeated_finish_is_awaited_before_the_finishes_are_counted(
    manager: IsolatedJobManager,
    ledger: StudioJobLedger,
    authority: Authority,
    event_config: dict[str, object],
) -> None:
    """The record is terminal once the first finish is applied, before its repeat arrives.

    The authority applies the first finish and drops its reply, so ``wait`` can return on the
    terminal record while the supervising generation is still sending the identical repeat.
    An authority that is half a second slow in taking that repeat makes the order certain: the
    stop is checked only after the authority has seen both finishes.

    Parameters
    ----------
    manager, ledger, authority, event_config :
        The collaborators of :func:`exercise_event_stop`.
    """
    stored: list[str] = []

    def slow_to_take_the_repeat(operation: str) -> None:
        """Note the stored state when a finish arrives, and take the second one late."""
        if operation == "finish":
            stored.extend(record.status for record in ledger.list_records())
            if len(stored) == 2:
                time.sleep(0.5)

    authority.arriving = slow_to_take_the_repeat
    exercise_event_stop(manager, ledger, authority, event_config, "cancel")
    assert stored == ["cancelling", "cancelled"]
