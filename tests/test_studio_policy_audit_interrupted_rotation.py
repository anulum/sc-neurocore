# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio audit logs that are lost, and rotations that end halfway

"""A log that was taken away breaks the chain; a rotation that a process did not finish does not.

A rotation writes the new log as ``<log>.next``, sets the full one aside and then renames the
new one into its place. The tests put the files where a process leaves them that ends in between.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from sc_neurocore.studio.platform.policy import AuditSinkError, JsonlAuditSink
from tests.studio_audit_lock_support import EVENT


def rotated_log(tmp_path: Path) -> tuple[JsonlAuditSink, Path]:
    """Return a sink that sets a log aside after two events, and a log with one older log."""
    path = tmp_path / "audit.jsonl"
    JsonlAuditSink(path).record(EVENT)
    sink = JsonlAuditSink(path, rotation_bytes=2 * path.stat().st_size)
    for _ in range(2):
        sink.record(EVENT)
    assert names(tmp_path) == ["audit.jsonl", "audit.jsonl.1"]
    return sink, path


def names(folder: Path) -> list[str]:
    """Return the names of the logs in a folder."""
    return sorted(entry.name for entry in folder.iterdir() if entry.is_file())


def move_away(path: Path) -> None:
    """Move a log to another folder."""
    elsewhere = path.parent / "elsewhere"
    elsewhere.mkdir()
    path.rename(elsewhere / path.name)


def empty(path: Path) -> None:
    """Leave the log without a row."""
    path.write_bytes(b"")


@pytest.mark.parametrize("lose", [Path.unlink, empty, move_away], ids=["gone", "emptied", "moved"])
def test_a_lost_log_breaks_the_chain(tmp_path: Path, lose: Callable[[Path], None]) -> None:
    """The next event is recorded, and the status then says that rows between are missing."""
    sink, path = rotated_log(tmp_path)
    lose(path)

    sink.record(EVENT)

    status = sink.status()
    assert (status.healthy, status.integrity_error) == (False, "AuditIntegrityChainMismatch")


def test_a_rotation_that_a_process_did_not_finish_is_finished(tmp_path: Path) -> None:
    """The row that was written for the new log keeps its place in the chain."""
    sink, path = rotated_log(tmp_path)
    path.rename(path.with_name("audit.jsonl.next"))

    sink.record(EVENT)

    status = sink.status()
    assert (status.integrity_verified, status.retained_event_count) == (True, 4)
    assert names(tmp_path) == ["audit.jsonl", "audit.jsonl.1"]


def test_a_new_log_from_before_the_rotation_is_written_again(tmp_path: Path) -> None:
    """The full log is still in its place, so the row of the ended process never counted."""
    sink, path = rotated_log(tmp_path)
    path.with_name("audit.jsonl.next").write_bytes(path.read_bytes() * 3)
    for _ in range(2):
        sink.record(EVENT)

    status = sink.status()
    assert (status.integrity_verified, status.retained_event_count) == (True, 5)
    assert names(tmp_path) == ["audit.jsonl", "audit.jsonl.1", "audit.jsonl.2"]


def test_a_new_log_from_before_the_rotation_hides_no_lost_log(tmp_path: Path) -> None:
    """Its row names one of the lost rows, so it does not fit behind the older log."""
    sink, path = rotated_log(tmp_path)
    sink.record(EVENT)
    beginning = path.with_name("audit.jsonl.next")
    other = tmp_path / "other" / path.name
    other.parent.mkdir()
    other.write_bytes(path.read_bytes())
    JsonlAuditSink(other).record(EVENT)
    beginning.write_bytes(other.read_bytes().splitlines(keepends=True)[-1])
    path.unlink()

    sink.record(EVENT)

    status = sink.status()
    assert (status.healthy, status.integrity_error) == (False, "AuditIntegrityChainMismatch")


def test_a_rotation_that_cannot_be_done_leaves_every_log_in_its_place(tmp_path: Path) -> None:
    """The event is refused, and the chain goes on once the way is free again."""
    path = tmp_path / "audit.jsonl"
    sink = JsonlAuditSink(path, rotation_bytes=1, retained_files=1)
    sink.record(EVENT)
    before = path.read_bytes()
    in_the_way = path.with_name("audit.jsonl.1")
    in_the_way.mkdir()

    with pytest.raises(AuditSinkError, match="append failed"):
        sink.record(EVENT)

    assert (names(tmp_path), path.read_bytes()) == (["audit.jsonl"], before)
    in_the_way.rmdir()
    sink.record(EVENT)
    status = sink.status()
    assert (status.integrity_verified, status.retained_event_count) == (True, 2)
