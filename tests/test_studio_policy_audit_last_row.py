# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The end of the Studio audit log that the next event builds on

"""An event finds the row before it at the end of the log, whatever stands in front of it."""

from __future__ import annotations

import tracemalloc
from pathlib import Path

import pytest

from sc_neurocore.studio.platform.policy import AuditEvent, JsonlAuditSink


def event(principal: str = "operator-7") -> AuditEvent:
    """Return an event; the length of the name sets the length of its row."""
    return AuditEvent(
        action="studio.auth.login",
        route="/api/studio/auth/login",
        principal_id=principal,
        decision="allow",
        reason="authorized",
    )


def test_rows_of_every_length_are_found_from_the_end(tmp_path: Path) -> None:
    """Short rows, rows about as long as one read, and rows of several reads form one chain."""
    sink = JsonlAuditSink(tmp_path / "audit.jsonl")
    lengths = [1, *range(7800, 8300, 7), 1, 16_384, 50_000, 1, 1]

    for length in lengths:
        sink.record(event("p" * length))

    status = sink.status()
    assert (status.integrity_verified, status.retained_event_count) == (True, len(lengths))


@pytest.mark.parametrize("blank", ["\n", "\n \n\t\n", "\n" * 9000], ids=["one", "some", "many"])
def test_blank_lines_at_the_end_hide_no_row(tmp_path: Path, blank: str) -> None:
    """The row before the blank lines is still the one that the next event names."""
    path = tmp_path / "audit.jsonl"
    sink = JsonlAuditSink(path)
    sink.record(event())
    with path.open("a", encoding="utf-8") as log:
        log.write(blank)

    sink.record(event())

    status = sink.status()
    assert (status.integrity_verified, status.retained_event_count) == (True, 2)


@pytest.mark.parametrize("blank", ["", "\n", " \n" * 9000], ids=["empty", "one", "many"])
def test_a_log_without_a_row_starts_a_chain(tmp_path: Path, blank: str) -> None:
    """The first event of a log that holds nothing yet names no predecessor."""
    path = tmp_path / "audit.jsonl"
    path.write_text(blank, encoding="utf-8")
    sink = JsonlAuditSink(path)

    sink.record(event())

    assert [row["previous_event_hash"] for row in sink.export_recent().events] == [None]


def test_a_row_without_its_newline_keeps_its_line(tmp_path: Path) -> None:
    """A write that ended one byte too early costs neither its own row nor the next one."""
    path = tmp_path / "audit.jsonl"
    sink = JsonlAuditSink(path)
    sink.record(event())
    path.write_bytes(path.read_bytes().removesuffix(b"\n"))

    sink.record(event())

    status = sink.status()
    assert (status.healthy, status.retained_event_count) == (True, 2)


def test_an_event_does_not_read_the_whole_log(tmp_path: Path) -> None:
    """Behind 20 MB of rows an event needs as little memory as behind one."""
    path = tmp_path / "audit.jsonl"
    sink = JsonlAuditSink(path)
    sink.record(event())
    row = path.read_bytes()
    path.write_bytes(row * (20_000_000 // len(row)))

    tracemalloc.start()
    try:
        sink.record(event())
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak < 1_000_000
