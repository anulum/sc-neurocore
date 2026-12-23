# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio audit chain under requests from several threads

"""Requests that are answered at the same time leave one unbroken audit chain."""

from __future__ import annotations

import json
import sys
import threading
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from sc_neurocore.studio.platform.policy import AuditEvent, AuditSinkStatus, JsonlAuditSink

WRITERS = 4
EVENTS = 25


@pytest.fixture(autouse=True)
def eager_threads() -> Iterator[None]:
    """Let the interpreter change threads as often as it can, as on a busy server."""
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    yield
    sys.setswitchinterval(interval)


def write_from_all_sides(
    sink: JsonlAuditSink, look: Callable[[], AuditSinkStatus] | None = None
) -> list[AuditSinkStatus]:
    """Record events from several threads at once, and look at the sink from one more until they end."""
    failures: list[BaseException] = []
    seen: list[AuditSinkStatus] = []
    start = threading.Barrier(WRITERS)

    def requests(writer: int) -> None:
        """Record the events of one writer in order."""
        try:
            start.wait()
            for number in range(EVENTS):
                sink.record(
                    AuditEvent(
                        action="studio.auth.login",
                        route="/api/studio/auth/login",
                        principal_id=f"writer-{writer}",
                        decision="allow",
                        reason="authorized",
                        request_id=str(number),
                    )
                )
        except BaseException as error:
            failures.append(error)

    threads = [threading.Thread(target=requests, args=(writer,)) for writer in range(WRITERS)]
    for thread in threads:
        thread.start()
    while look is not None and any(thread.is_alive() for thread in threads):
        seen.append(look())
    for thread in threads:
        thread.join()
    assert failures == []
    return seen


def test_events_of_several_threads_form_one_chain(tmp_path: Path) -> None:
    """Every event names the one before it, none is lost, and each writer's order is kept."""
    path = tmp_path / "audit.jsonl"
    sink = JsonlAuditSink(path)

    write_from_all_sides(sink)

    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    before = [None, *(row["event_hash"] for row in rows[:-1])]
    assert [row["previous_event_hash"] for row in rows] == before
    for writer in range(WRITERS):
        mine = [int(row["request_id"]) for row in rows if row["principal_id"] == f"writer-{writer}"]
        assert mine == list(range(EVENTS))
    status = sink.status()
    assert (status.integrity_verified, status.retained_event_count) == (True, WRITERS * EVENTS)


def test_a_rotation_between_two_requests_breaks_nothing(tmp_path: Path) -> None:
    """The chain runs through every rotated log, and each of them holds the rows of its turn."""
    sink = JsonlAuditSink(
        tmp_path / "audit.jsonl", rotation_bytes=1500, retained_files=WRITERS * EVENTS
    )

    write_from_all_sides(sink)

    assert len(list(tmp_path.iterdir())) > 10
    status = sink.status()
    assert (status.integrity_verified, status.retained_event_count) == (True, WRITERS * EVENTS)


def test_a_reader_never_sees_half_a_rotation(tmp_path: Path) -> None:
    """Whoever looks while events are written finds a verified chain that only grows."""
    sink = JsonlAuditSink(
        tmp_path / "audit.jsonl", rotation_bytes=1500, retained_files=WRITERS * EVENTS
    )

    seen = write_from_all_sides(sink, look=sink.status)

    assert seen, "the writers ended before anybody could look"
    assert {(status.integrity_verified, status.integrity_error) for status in seen} == {
        (True, None)
    }
    counts = [status.retained_event_count or 0 for status in seen]
    assert counts == sorted(counts)
    assert sink.export_recent(limit=1000).event_count == WRITERS * EVENTS
