# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — What a busy audit log keeps waiting, and who may hold it

"""A busy audit log delays only what is recorded, for one wait, and only its account may hold it."""

from __future__ import annotations

import os
import stat
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import pytest
from anyio import create_task_group, run, sleep, to_thread
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from sc_neurocore.studio.api.decisions import RecordedDecisions
from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform import (
    PolicyGateway,
    RoutePolicy,
    RouteVisibility,
    StudioRuntimeSettings,
)
from sc_neurocore.studio.platform.audit_log_lock import audit_lock_path
from sc_neurocore.studio.platform.policy import AuditSinkError, JsonlAuditSink
from tests.studio_audit_lock_support import (
    EVENT,
    held_by_a_writer_then_by_a_reader,
    held_by_somebody_else,
)
from tools.host_limits import time_limit

ORIGIN = "http://127.0.0.1:8001"


@contextmanager
def studio(tmp_path: Path, *, enforced: bool) -> Iterator[tuple[TestClient, Path]]:
    """Serve a Studio from one event loop, beside an audit log with one event."""
    log = tmp_path / "audit.jsonl"
    JsonlAuditSink(log).record(EVENT)
    settings = StudioRuntimeSettings(
        allowed_hosts=("testserver",),
        audit_log_path=str(log),
        enforce_route_policies=enforced,
        job_root_path=str(tmp_path / "jobs"),
        websocket_allowed_origins=(ORIGIN,),
    )
    with TestClient(create_app(settings), headers={"sec-fetch-site": "none"}) as client:
        yield client, log


def refused_request(client: TestClient) -> int:
    """Ask for a page without a principal and return the status of the refusal."""
    return client.get("/api/studio/audit/export").status_code


def refused_socket(client: TestClient) -> int:
    """Open the progress socket without a principal and return the code it is closed with."""
    with (
        pytest.raises(WebSocketDisconnect) as closed,
        client.websocket_connect("/ws/progress", headers={"origin": ORIGIN}),
    ):
        pass
    return closed.value.code


@pytest.mark.parametrize(("recorded", "refusal"), [(refused_request, 401), (refused_socket, 1008)])
def test_a_held_log_delays_only_what_is_recorded(
    tmp_path: Path, recorded: Callable[[TestClient], int], refusal: int
) -> None:
    """The service answers others while a decision waits for its row, and then decides as ever."""
    with studio(tmp_path, enforced=True) as (client, log), ThreadPoolExecutor(1) as pool:
        with held_by_somebody_else(log):
            decision = pool.submit(recorded, client)
            answers = [client.get("/api/health").status_code for _ in range(20)]
            waits = not decision.done()
        assert (answers, waits) == ([200] * 20, True)
        assert decision.result(timeout=time_limit(30)) == refusal
    assert JsonlAuditSink(log).status().retained_event_count == 2


async def leave_one_thread() -> None:
    """Let the routes of the service run one at a time."""
    to_thread.current_default_thread_limiter().total_tokens = 1


def test_a_waiting_decision_leaves_the_threads_of_the_routes_free(tmp_path: Path) -> None:
    """The only thread that runs routes answers others while a decision waits for its row."""
    with studio(tmp_path, enforced=True) as (client, log), ThreadPoolExecutor(1) as pool:
        assert client.portal is not None
        client.portal.call(leave_one_thread)
        with held_by_somebody_else(log):
            decision = pool.submit(refused_request, client)
            answers = [client.get("/api/templates").status_code for _ in range(50)]
            waits = not decision.done()
        assert (answers, waits) == ([200] * 50, True)
        assert decision.result(timeout=time_limit(30)) == 401


def test_the_health_check_needs_no_worker_thread(tmp_path: Path) -> None:
    """It answers while a route of the service has the last thread and waits for the log."""

    async def threads_in_use() -> float:
        return to_thread.current_default_thread_limiter().borrowed_tokens

    with studio(tmp_path, enforced=False) as (client, log), ThreadPoolExecutor(1) as pool:
        assert client.portal is not None
        client.portal.call(leave_one_thread)
        with held_by_somebody_else(log):
            waiting = pool.submit(client.post, "/api/studio/auth/logout")
            while client.portal.call(threads_in_use) < 1:
                assert not waiting.done(), waiting.result().text
            assert client.get("/api/health").status_code == 200
            assert not waiting.done()
        assert waiting.result(timeout=time_limit(30)).status_code == 200


def test_a_decision_without_a_free_thread_is_refused_after_a_while(tmp_path: Path) -> None:
    """Requests do not pile up behind a log that cannot be had, and nothing is recorded then.

    A request to a public route needs no row, so it does not stand in that line.
    """
    log = tmp_path / "audit.jsonl"
    sink = JsonlAuditSink(log)
    sink.record(EVENT)
    decisions = RecordedDecisions(PolicyGateway(audit_sink=sink), threads=1, line_seconds=0.1)
    recorded = RoutePolicy(visibility=RouteVisibility.AUTHENTICATED, audit_action="studio.test")
    public = RoutePolicy(visibility=RouteVisibility.PUBLIC, audit_action="studio.test.public")
    outcomes: list[str] = []

    async def ask(request_id: str, policy: RoutePolicy = recorded) -> None:
        try:
            decision = await decisions.authorize(
                policy,
                principal=None,
                route="/api/test",
                request_id=request_id,
                identity_failure_reason=None,
            )
        except AuditSinkError:
            outcomes.append("refused")
        else:
            outcomes.append(decision.reason)

    async def two_at_once() -> None:
        hold = held_by_somebody_else(log)
        async with create_task_group() as both:
            with hold:
                both.start_soon(ask, "first")
                both.start_soon(ask, "second")
                while not outcomes:
                    await sleep(0.01)
                await ask("third", public)

    run(two_at_once)

    assert outcomes == ["refused", "public_route", "missing_principal"]
    assert [row["request_id"] for row in sink.export_recent().events] == [None, "first"]


def test_events_that_arrive_together_wait_once(tmp_path: Path) -> None:
    """The turn among the threads counts into the wait, so the last is refused with the first."""
    log = tmp_path / "audit.jsonl"
    second = time_limit(1.0)
    sink = JsonlAuditSink(log, lock_timeout_seconds=second)
    sink.record(EVENT)

    def refused(_: int) -> float:
        started = time.monotonic()
        with pytest.raises(AuditSinkError, match="append failed"):
            sink.record(EVENT)
        return time.monotonic() - started

    with held_by_somebody_else(log), ThreadPoolExecutor(5) as pool:
        waits = list(pool.map(refused, range(5)))

    assert min(waits) > 0.5 * second
    assert max(waits) < 2.5 * second, "five waits, one behind the other, take five times as long"
    assert sink.status().last_error == "AuditLogBusy"


def test_an_event_that_waited_for_its_turn_has_less_time_for_the_lock(tmp_path: Path) -> None:
    """Half of its wait went by behind another event, so only the other half is left."""
    log = tmp_path / "audit.jsonl"
    second = time_limit(1.0)
    sink = JsonlAuditSink(log, lock_timeout_seconds=3.0 * second)
    sink.record(EVENT)

    with held_by_somebody_else(log), ThreadPoolExecutor(1) as pool:
        before = pool.submit(sink.record, EVENT)
        time.sleep(1.5 * second)
        started = time.monotonic()
        with pytest.raises(AuditSinkError, match="append failed"):
            sink.record(EVENT)
        waited = time.monotonic() - started
        assert isinstance(before.exception(), AuditSinkError)

    assert 2.5 < waited / second < 4.0, (
        "a whole wait for the lock after the turn takes four and a half"
    )


def test_one_wait_covers_a_writer_and_the_readers_after_it(tmp_path: Path) -> None:
    """Whoever comes next does not start the wait anew."""
    log = tmp_path / "audit.jsonl"
    second = time_limit(1.0)
    sink = JsonlAuditSink(log, lock_timeout_seconds=3.0 * second)
    sink.record(EVENT)

    with held_by_a_writer_then_by_a_reader(log, seconds=2.0 * second):
        started = time.monotonic()
        with pytest.raises(AuditSinkError, match="append failed"):
            sink.record(EVENT)
        waited = time.monotonic() - started

    assert 2.5 < waited / second < 4.0, "two for the writer and three for the readers take five"


@pytest.mark.skipif(os.name == "nt", reason="Windows has no such modes")
@pytest.mark.parametrize(
    "opened", [0o755, 0o750, 0o701], ids=["to all", "to the group", "to enter"]
)
def test_no_other_account_can_open_the_lock(tmp_path: Path, opened: int) -> None:
    """The folder of the lock is closed to them, also after somebody has opened it."""
    log = tmp_path / "audit.jsonl"
    sink = JsonlAuditSink(log)
    folder = audit_lock_path(log).parent
    for _ in range(2):
        sink.record(EVENT)
        assert stat.S_IMODE(folder.stat().st_mode) == 0o700
        folder.chmod(opened)


@pytest.mark.skipif(os.name == "nt", reason="Windows has no such modes")
def test_a_lock_of_another_account_refuses_by_name(tmp_path: Path) -> None:
    """Without entry to the folder neither an event nor an export goes on as if it held the log."""
    log = tmp_path / "audit.jsonl"
    sink = JsonlAuditSink(log)
    sink.record(EVENT)
    folder = audit_lock_path(log).parent
    folder.chmod(0o000)
    assert not os.access(folder, os.X_OK), "file modes do not bind this user"
    try:
        with pytest.raises(AuditSinkError, match="append failed"):
            sink.record(EVENT)
        with pytest.raises(AuditSinkError, match="export failed"):
            sink.export_recent()
        assert sink.status().last_error == "AuditLogLockUnavailable"
    finally:
        folder.chmod(0o700)
    assert sink.export_recent().event_count == 1
