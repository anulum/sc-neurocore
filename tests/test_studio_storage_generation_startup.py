# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — launched generations that must not run their task

"""A worker that cannot or must not start never runs its task, and the job still ends.

Each case starts the real launcher service process, which spawns the real
bootstrap and worker running a reviewed named analysis task. The storage
authority is the real supervision and finish handlers over a real SQLite
ledger with delegated admission. Same-identity runs establish function only;
the three-identity proof belongs to the disposable container acceptance.
"""

from __future__ import annotations

from collections.abc import Iterator
import os
from pathlib import Path
import re
import select
import signal
import socket
import subprocess
import sys
import threading
import time

import pytest

from sc_neurocore.studio.platform.jobs_ledger import StudioJobLedger
from sc_neurocore.studio.platform.jobs_ledger_supervisor import supervisor_identity
from sc_neurocore.studio.platform.jobs_process_state import process_exited
from sc_neurocore.studio.platform.jobs_worker_refusals import HOST_TOO_BUSY
from sc_neurocore.studio.platform.storage_generation_supervisor import supervise_generation
from sc_neurocore.studio.platform.storage_launcher_protocol import LauncherResponse
from sc_neurocore.studio.platform.storage_worker_grant import GRANT_ENDPOINT_NAME
from tests.studio_storage_generation_support import Authority, LauncherRelay
from tests.studio_storage_launcher_support import Launcher
from tests.studio_storage_supervision_support import JOB, admit

from tests.studio_storage_generation_runs import (
    SIMULATE,
    analysis_job,
    api_runtime,
    reservations,
    sealed,
    workers,
)
from tests.studio_storage_generation_runs import authority as authority
from tests.studio_storage_generation_runs import base as base
from tests.studio_storage_generation_runs import launcher as launcher
from tests.studio_storage_generation_runs import ledger as ledger
from tools.host_limits import time_limit

#: How long a real process may take to reach the place a case waits for.
REACHED_SECONDS = time_limit(300)


def _exited(pid: int) -> None:
    """Wait until the process ``pid`` has ended."""
    deadline = time.monotonic() + REACHED_SECONDS
    while not process_exited(pid):
        assert time.monotonic() < deadline
        time.sleep(0.02)


def _asked_for_the_grant() -> None:
    """Wait until a connection waits at the grant endpoint, which this process listens on."""
    deadline = time.monotonic() + REACHED_SECONDS
    for name in os.listdir("/proc/self/fd"):
        try:
            if not os.readlink(f"/proc/self/fd/{name}").startswith("socket:"):
                continue
            held = socket.socket(fileno=os.dup(int(name)))
        except OSError:  # closed by another thread since the folder was read
            continue
        with held:
            listens = held.getsockopt(socket.SOL_SOCKET, socket.SO_ACCEPTCONN)
            if listens and str(held.getsockname()).endswith(f"/{GRANT_ENDPOINT_NAME}"):
                assert select.select([held], [], [], deadline - time.monotonic())[0]
                return
    raise AssertionError("this process holds no grant endpoint")


@pytest.fixture
def relay(base: Path, launcher: Launcher) -> Iterator[LauncherRelay]:
    """Stand on the way between the supervisor and the real launcher for one test."""
    between = LauncherRelay(base / "sock" / "relay.sock", launcher.socket_path)
    try:
        yield between
    finally:
        between.close()


def _suspend_the_launched_worker(relay: LauncherRelay) -> list[int]:
    """Suspend the next worker before the supervisor learns of it; its PID is then in the list."""
    suspended: list[int] = []

    def suspend(response: LauncherResponse) -> None:
        """Suspend the process that the launcher names in its reply."""
        assert response.pid is not None
        os.kill(response.pid, signal.SIGSTOP)
        suspended.append(response.pid)

    relay.before_reply["launch"] = suspend
    return suspended


def test_a_worker_that_exited_before_its_grant_fails_the_unstarted_job(
    base: Path, relay: LauncherRelay, ledger: StudioJobLedger, authority: Authority
) -> None:
    """The launch reply is lost until the bootstrap has refused an unknown task."""

    def exited(response: LauncherResponse) -> None:
        """Wait for the actual bootstrap to exit before its reply is dropped."""
        assert response.pid is not None
        _exited(response.pid)

    admit(ledger, supervisor=supervisor_identity())
    relay.lose_reply["launch"] = 1
    relay.before_reply["launch"] = exited
    runtime = api_runtime(base, authority, launcher_socket=relay.path)
    job = analysis_job(SIMULATE, task="analysis.unknown")
    sealed(supervise_generation(runtime, job, cancel=threading.Event()))
    record = ledger.record(JOB)
    assert (record.status, record.error) == ("failed", "Studio process worker exited with 2.")
    assert record.public_error == "Studio process worker exited with 2."
    assert record.to_public_dict()["error"] == record.public_error
    assert (record.started_at_utc, workers(ledger), reservations(ledger)) == (None, 0, [])


def test_a_worker_that_exits_before_asking_for_its_grant_is_reported_as_such(
    base: Path, launcher: Launcher, ledger: StudioJobLedger, authority: Authority
) -> None:
    """A bootstrap that refused before connecting ends the wait when the launcher reports it gone.

    The grant deadline is far longer than the run: had the supervisor waited for it,
    the job would carry the grant timeout, not the worker's exit.

    Parameters
    ----------
    base : Path
        The test's namespace.
    launcher : Launcher
        The real launcher service.
    ledger : StudioJobLedger
        The real ledger.
    authority : Authority
        The real storage authority handlers.
    """
    admit(ledger, supervisor=supervisor_identity())
    runtime = api_runtime(base, authority, grant_timeout_seconds=time_limit(300))
    job = analysis_job(SIMULATE, task="analysis.unknown")
    sealed(supervise_generation(runtime, job, cancel=threading.Event()))
    record = ledger.record(JOB)
    expected = "Studio process worker exited with 2 before requesting its grant."
    assert (record.status, record.error, record.public_error) == ("failed", expected, expected)
    assert record.to_public_dict()["error"] == record.public_error
    assert (record.started_at_utc, workers(ledger), reservations(ledger)) == (None, 0, [])


def test_a_worker_that_asked_then_ended_is_reported_as_having_asked(
    base: Path, relay: LauncherRelay, ledger: StudioJobLedger, authority: Authority
) -> None:
    """A worker that connected for its grant and ended before it was given is told apart.

    The worker is suspended until the supervisor, finding no connection, asks the launcher
    about it. On the way of that question the worker goes on, connects and is killed, so its
    connection waits at the endpoint when the launcher answers that it has stopped.

    Parameters
    ----------
    base : Path
        The test's namespace.
    relay : LauncherRelay
        The way to the real launcher service.
    ledger : StudioJobLedger
        The real ledger.
    authority : Authority
        The real storage authority handlers.
    """
    suspended = _suspend_the_launched_worker(relay)

    def ask_and_end() -> None:
        """Let the worker connect for its grant, then kill it."""
        (worker,) = suspended
        os.kill(worker, signal.SIGCONT)
        _asked_for_the_grant()
        os.kill(worker, signal.SIGKILL)
        _exited(worker)

    relay.before_request["status"] = ask_and_end
    admit(ledger, supervisor=supervisor_identity())
    runtime = api_runtime(
        base,
        authority,
        launcher_socket=relay.path,
        grant_timeout_seconds=2 * REACHED_SECONDS,
        transfer_timeout_seconds=2 * REACHED_SECONDS,
    )
    sealed(supervise_generation(runtime, analysis_job(SIMULATE), cancel=threading.Event()))
    record = ledger.record(JOB)
    expected = (
        "Studio process worker exited with -9 after requesting its grant, before it was given."
    )
    assert (record.status, record.error, record.public_error) == ("failed", expected, expected)
    assert (record.started_at_utc, workers(ledger), reservations(ledger)) == (None, 0, [])


def test_too_many_strangers_at_the_endpoint_fail_the_unstarted_job(
    base: Path, relay: LauncherRelay, ledger: StudioJobLedger, authority: Authority
) -> None:
    """Connections of another process are counted, and one more than the budget ends the grant.

    The worker is suspended before it asks. This process then connects once more often than the
    runtime tolerates; its process ID is not the one that the launcher reported.

    Parameters
    ----------
    base : Path
        The test's namespace.
    relay : LauncherRelay
        The way to the real launcher service.
    ledger : StudioJobLedger
        The real ledger.
    authority : Authority
        The real storage authority handlers.
    """
    suspended = _suspend_the_launched_worker(relay)
    suspend = relay.before_reply["launch"]
    runtime = api_runtime(base, authority, launcher_socket=relay.path)

    def suspend_and_connect(response: LauncherResponse) -> None:
        """Hold the worker and leave connections of this process in the backlog."""
        suspend(response)
        (endpoint,) = base.rglob(GRANT_ENDPOINT_NAME)
        for _ in range(runtime.attempts + 1):
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as stranger:
                stranger.connect(str(endpoint))

    relay.before_reply["launch"] = suspend_and_connect
    admit(ledger, supervisor=supervisor_identity())
    sealed(supervise_generation(runtime, analysis_job(SIMULATE), cancel=threading.Event()))
    record = ledger.record(JOB)
    assert (record.status, record.error, record.public_error) == (
        "failed",
        "Studio worker grant failed: worker grant refused unverified connections",
        "Studio worker grant failed.",
    )
    assert (record.started_at_utc, workers(ledger), reservations(ledger)) == (None, 0, [])
    assert process_exited(suspended[0])


def test_a_worker_that_never_asks_is_waited_for_until_the_grant_deadline(
    base: Path, relay: LauncherRelay, ledger: StudioJobLedger, authority: Authority
) -> None:
    """A worker that stays alive without connecting is stopped when the grant deadline ends.

    Parameters
    ----------
    base : Path
        The test's namespace.
    relay : LauncherRelay
        The way to the real launcher service.
    ledger : StudioJobLedger
        The real ledger.
    authority : Authority
        The real storage authority handlers.
    """
    suspended = _suspend_the_launched_worker(relay)
    admit(ledger, supervisor=supervisor_identity())
    runtime = api_runtime(
        base,
        authority,
        launcher_socket=relay.path,
        grant_timeout_seconds=3.0,  # expires: the worker is held before it asks
    )
    sealed(supervise_generation(runtime, analysis_job(SIMULATE), cancel=threading.Event()))
    record = ledger.record(JOB)
    assert record.status == "failed"
    assert record.error == (
        "Studio worker grant failed: launched worker did not request its grant in time"
    )
    # The caller learns that nothing ran and that the same request may succeed.
    assert record.public_error == HOST_TOO_BUSY
    assert (record.started_at_utc, workers(ledger), reservations(ledger)) == (None, 0, [])
    assert relay.seen.count("status") > 1
    assert process_exited(suspended[0])


@pytest.mark.parametrize(
    "before,reply,status",
    [
        ("cancelling", "sealed", "cancelled"),
        ("foreign", "refused", "pending"),
    ],
)
def test_a_worker_the_authority_does_not_start_never_gets_its_grant(
    base: Path,
    launcher: Launcher,
    ledger: StudioJobLedger,
    authority: Authority,
    before: str,
    reply: str,
    status: str,
) -> None:
    """A cancelled or foreign job registers no worker and runs no task."""
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    try:
        if before == "cancelling":
            admit(ledger, supervisor=supervisor_identity())
            ledger.transition(JOB, "cancelling")
        else:
            admit(ledger, supervisor=supervisor_identity(other.pid))
        response = supervise_generation(
            api_runtime(base, authority), analysis_job(SIMULATE), cancel=threading.Event()
        )
    finally:
        other.kill()
        other.wait(timeout=time_limit(300))
    assert response.reply == reply
    record = ledger.record(JOB)
    assert (record.status, record.error) == (status, None)
    assert record.public_error is None and record.to_public_dict()["error"] is None
    assert workers(ledger) == 0
    assert authority.seen[:2] == ["start", "finish"]


def test_unanswered_registration_fails_after_the_worker_is_stopped(
    base: Path, launcher: Launcher, ledger: StudioJobLedger, authority: Authority
) -> None:
    """Every start reply lost: no grant; the registered worker is stopped, then finished."""
    admit(ledger, supervisor=supervisor_identity())
    authority.lose["start"] = 3
    sealed(
        supervise_generation(
            api_runtime(base, authority), analysis_job(SIMULATE), cancel=threading.Event()
        )
    )
    record = ledger.record(JOB)
    assert (record.status, record.error) == (
        "failed",
        "Studio worker could not start: registration unanswered.",
    )
    assert record.public_error == "Studio worker could not start: registration unanswered."
    assert record.to_public_dict()["error"] == record.public_error
    assert reservations(ledger) == []


def test_refused_launch_fails_the_unstarted_job(
    base: Path, launcher: Launcher, ledger: StudioJobLedger, authority: Authority
) -> None:
    """A spool the launcher does not serve is refused; the job fails and frees capacity."""
    admit(ledger, supervisor=supervisor_identity())
    other = base / "other"
    other.mkdir(mode=0o750)
    runtime = api_runtime(base, authority, spool_root=other)
    sealed(supervise_generation(runtime, analysis_job(SIMULATE), cancel=threading.Event()))
    record = ledger.record(JOB)
    assert (record.status, record.error) == (
        "failed",
        "Studio worker could not start: launcher refused (spool).",
    )
    assert record.public_error == "Studio worker could not start: launcher refused (spool)."
    assert record.to_public_dict()["error"] == record.public_error
    assert (record.started_at_utc, reservations(ledger)) == (None, [])


def test_a_recording_job_without_its_requester_fails_before_any_launch(
    base: Path, ledger: StudioJobLedger, authority: Authority
) -> None:
    """The storage service releases a recording only to the person whose job was admitted."""
    admit(ledger, supervisor=supervisor_identity())
    job = analysis_job({}, task="recording.run")
    sealed(supervise_generation(api_runtime(base, authority), job, cancel=threading.Event()))
    record = ledger.record(JOB)
    assert record.status == "failed" and record.error is not None
    assert record.error.endswith("recording generation has no admitted requester")
    assert (record.started_at_utc, reservations(ledger)) == (None, [])
    assert list((base / "spool").iterdir()) == []


@pytest.mark.parametrize("fault", ["missing-spool", "long-endpoint", "endpoint-refused"])
def test_staging_and_endpoint_failures_fail_before_any_launch(
    base: Path, ledger: StudioJobLedger, authority: Authority, fault: str
) -> None:
    """Nothing is launched when the spool or the grant endpoint cannot be prepared.

    Parameters
    ----------
    base : Path
        The test's namespace.
    ledger : StudioJobLedger
        The real ledger.
    authority : Authority
        The real storage authority handlers.
    fault : str
        A missing spool, an endpoint path too long for a Unix socket, or an
        entry that already has the endpoint's name.
    """
    admit(ledger, supervisor=supervisor_identity())
    root = base / "absent"
    if fault == "long-endpoint":
        root = base / ("s" * 60)
        root.mkdir(mode=0o750)
    if fault == "endpoint-refused":
        root = base / "spool"
        staging = [root]

        def occupy(event: str, arguments: tuple[object, ...]) -> None:
            """Put an entry with the endpoint's name beside the inputs while they are written."""
            if staging and event == "open" and arguments[0] == "payload.json":
                (inputs,) = staging.pop().glob("*/*/input")
                (inputs.parent / GRANT_ENDPOINT_NAME).touch()

        sys.addaudithook(occupy)
    runtime = api_runtime(base, authority, spool_root=root)
    sealed(supervise_generation(runtime, analysis_job(SIMULATE), cancel=threading.Event()))
    record = ledger.record(JOB)
    assert record.status == "failed" and record.error is not None
    if fault == "missing-spool":
        assert record.error.startswith("Studio worker could not start: spool:")
        assert record.public_error == "Studio worker could not start: spool."
    elif fault == "endpoint-refused":
        # A fault that is not a refusal written for the caller keeps its fixed public text.
        assert record.error == (
            "Studio worker could not start: grant endpoint: worker grant endpoint already exists"
        )
        assert record.public_error == "Studio worker could not start: grant endpoint."
    else:
        # The operator is told the length to cut, not only that the endpoint failed.
        told = re.fullmatch(
            r"Studio worker could not start: its grant endpoint path is (\d+) bytes; "
            r"a Unix socket path must be shorter than 108 bytes\.",
            record.error,
        )
        assert told is not None, record.error
        assert int(told.group(1)) >= 108
        assert record.public_error == record.error
    assert record.to_public_dict()["error"] == record.public_error
    assert reservations(ledger) == []
