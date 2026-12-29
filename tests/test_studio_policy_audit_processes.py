# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio audit chain under several processes

"""Processes that share one audit log leave one unbroken chain, or say why they cannot."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from sc_neurocore.studio.platform.audit_log_lock import audit_lock_path
from sc_neurocore.studio.platform.policy import AuditSinkError, JsonlAuditSink
from tests.studio_audit_lock_support import EVENT, held_by_somebody_else

ROOT = Path(__file__).resolve().parents[1]
WRITERS = 3
EVENTS = 40
WRITER = """
import sys
from pathlib import Path
from sc_neurocore.studio.platform.policy import AuditEvent, JsonlAuditSink

path, name, events, rotation, retained = sys.argv[1:]
sink = JsonlAuditSink(Path(path), rotation_bytes=int(rotation), retained_files=int(retained))
print("ready", flush=True)
sys.stdin.readline()
for number in range(int(events)):
    sink.record(AuditEvent(action="studio.auth.login", route="/api/studio/auth/login",
        principal_id=name, decision="allow", reason="authorized", request_id=str(number)))
"""


def writing_process(path: Path, name: str, rotation: int) -> subprocess.Popen[str]:
    """Start a process that records its events as soon as it is told to."""
    arguments = [str(path), name, str(EVENTS), str(rotation), str(WRITERS * EVENTS)]
    return subprocess.Popen(
        [sys.executable, "-P", "-c", WRITER, *arguments],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )


@pytest.mark.parametrize("rotation", [1500, 10_000_000], ids=["rotating", "one log"])
def test_events_of_several_processes_form_one_chain(tmp_path: Path, rotation: int) -> None:
    """None is lost, each writer's order is kept, and a reader beside them sees a whole chain."""
    path = tmp_path / "audit.jsonl"
    sink = JsonlAuditSink(path, rotation_bytes=rotation, retained_files=WRITERS * EVENTS)
    writers = [writing_process(path, f"writer-{number}", rotation) for number in range(WRITERS)]
    for writer in writers:
        assert writer.stdout is not None and writer.stdout.readline() == "ready\n"
    for writer in writers:
        assert writer.stdin is not None
        writer.stdin.write("go\n")
        writer.stdin.flush()
    seen = [sink.status().integrity_error]
    while any(writer.poll() is None for writer in writers):
        seen.append(sink.status().integrity_error)
    assert [writer.communicate()[0] for writer in writers] == [""] * WRITERS
    assert [writer.returncode for writer in writers] == [0] * WRITERS

    assert set(seen) == {None}
    status = sink.status()
    assert (status.integrity_verified, status.retained_event_count) == (True, WRITERS * EVENTS)
    rows = sink.export_recent(limit=1000).events
    for number in range(WRITERS):
        mine = [row["request_id"] for row in rows if row["principal_id"] == f"writer-{number}"]
        assert mine == [str(event) for event in range(EVENTS)]


def test_a_log_that_another_process_keeps_refuses_the_event_by_name(tmp_path: Path) -> None:
    """After the wait nothing is appended, the status names the reason, and later events pass."""
    path = tmp_path / "audit.jsonl"
    sink = JsonlAuditSink(path, lock_timeout_seconds=0.05)  # expires: the log stays busy
    sink.record(EVENT)
    before = path.read_bytes()

    with held_by_somebody_else(path):
        with pytest.raises(AuditSinkError, match="append failed"):
            sink.record(EVENT)
        with pytest.raises(AuditSinkError, match="export failed"):
            sink.export_recent()
        status = sink.status()
    assert (status.healthy, status.integrity_error) == (False, "AuditLogBusy")
    assert path.read_bytes() == before

    sink.record(EVENT)
    assert (sink.status().healthy, sink.status().retained_event_count) == (True, 2)


@pytest.mark.parametrize("other", ["file for the folder", "folder for the file", "text"])
def test_a_lock_that_is_something_else_refuses_the_event_by_name(
    tmp_path: Path, other: str
) -> None:
    """Whatever has the name of the lock file is no permission to write without one."""
    path = tmp_path / "audit.jsonl"
    lock = audit_lock_path(path)
    if other == "file for the folder":
        lock.parent.touch()
    elif other == "folder for the file":
        lock.mkdir(parents=True)
    else:
        lock.parent.mkdir()
        lock.write_text("not a lock of this service\n" * 20, encoding="utf-8")
    sink = JsonlAuditSink(path)

    with pytest.raises(AuditSinkError, match="append failed"):
        sink.record(EVENT)

    status = sink.status()
    assert (status.healthy, status.last_error) == (False, "AuditLogLockUnavailable")
    assert not path.exists()


def test_a_lock_that_is_read_only_lets_nobody_write_but_everybody_read(tmp_path: Path) -> None:
    """SQLite would begin without a lock there, and two writers could meet."""
    path = tmp_path / "audit.jsonl"
    sink = JsonlAuditSink(path)
    sink.record(EVENT)
    audit_lock_path(path).chmod(0o444)
    assert not os.access(audit_lock_path(path), os.W_OK), "file modes do not bind this user"

    with pytest.raises(AuditSinkError, match="append failed"):
        sink.record(EVENT)

    assert sink.status().last_error == "AuditLogLockUnavailable"
    assert sink.export_recent().event_count == 1


def test_reading_a_log_leaves_no_file_behind(tmp_path: Path) -> None:
    """A copy without a lock file, as in an archive, is read as it is."""
    original = tmp_path / "audit.jsonl"
    JsonlAuditSink(original).record(EVENT)
    archive = tmp_path / "archive"
    archive.mkdir()
    copy = archive / "audit.jsonl"
    copy.write_bytes(original.read_bytes())

    assert JsonlAuditSink(copy).export_recent().integrity_verified is True

    assert [entry.name for entry in archive.iterdir()] == ["audit.jsonl"]


@pytest.mark.parametrize("seconds", [0.0, -1.0, float("nan"), float("inf"), 86_401.0])
def test_a_wait_without_an_end_or_without_a_length_is_refused(
    tmp_path: Path, seconds: float
) -> None:
    """A request must neither wait for ever nor give up before it has asked."""
    with pytest.raises(ValueError, match="lock timeout must be positive and at most one day"):
        JsonlAuditSink(tmp_path / "audit.jsonl", lock_timeout_seconds=seconds)
