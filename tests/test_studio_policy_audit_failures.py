# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Studio policy audit failure handling tests

"""Audit failure handling tests for Studio policy."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from tests.studio_policy_support import policy_contract


def test_jsonl_audit_sink_reports_failed_append_policy(tmp_path: Path) -> None:
    """Report a sink whose log path is a directory as configured but unhealthy."""
    contract = policy_contract()
    audit_sink = contract["JsonlAuditSink"](tmp_path)

    with pytest.raises(contract["AuditSinkError"], match="append failed"):
        audit_sink.record(
            contract["AuditEvent"](
                action="studio.simulate.run",
                route="/api/simulate",
                principal_id="operator-7",
                decision="allow",
                reason="authorized",
            )
        )

    status = audit_sink.status()
    assert status.configured is True
    assert status.healthy is False
    assert status.path_configured is True
    assert status.sink_type == "jsonl"
    assert status.last_error == "AuditPathIsDirectory"


def test_jsonl_audit_sink_status_rejects_directory_log_path(tmp_path: Path) -> None:
    """Report a log path that is a directory as unhealthy, by name."""
    contract = policy_contract()
    audit_sink = contract["JsonlAuditSink"](tmp_path)

    status = audit_sink.status()

    assert status.configured is True
    assert status.healthy is False
    assert status.last_error == "AuditPathIsDirectory"


def test_jsonl_audit_sink_status_rejects_file_parent(tmp_path: Path) -> None:
    """Report a log whose parent is a file as unhealthy, by name."""
    contract = policy_contract()
    audit_parent = tmp_path / "not-a-directory"
    audit_parent.write_text("not a directory", encoding="utf-8")
    audit_sink = contract["JsonlAuditSink"](audit_parent / "studio.jsonl")

    status = audit_sink.status()

    assert status.configured is True
    assert status.healthy is False
    assert status.last_error == "AuditParentIsNotDirectory"


def test_jsonl_audit_sink_sanitizes_append_os_error(
    tmp_path: Path,
) -> None:
    """Refuse an append to a read-only log without its path, and leave the log unwritten."""
    contract = policy_contract()
    audit_path = tmp_path / "studio-audit.jsonl"
    audit_sink = contract["JsonlAuditSink"](audit_path)
    audit_path.touch(mode=0o444)
    assert not os.access(audit_path, os.W_OK), "file modes do not bind this user"

    with pytest.raises(contract["AuditSinkError"], match="append failed") as failure:
        audit_sink.record(
            contract["AuditEvent"](
                action="studio.simulate.run",
                route="/api/simulate",
                principal_id="operator-7",
                decision="allow",
                reason="authorized",
            )
        )

    assert str(audit_path) not in str(failure.value)
    assert audit_path.read_bytes() == b""
    status = audit_sink.status()
    assert status.healthy is False
    assert status.last_error == "PermissionError"


@pytest.mark.parametrize(
    ("last_row", "integrity_error"),
    [
        (b'{"event_hash":"ab', "AuditExportInvalidJson"),
        (b'["a list"]\n', "AuditExportInvalidRow"),
        (b"\xff\xfe\n", "AuditExportInvalidJson"),
    ],
    ids=["torn", "no object", "no text"],
)
def test_jsonl_audit_sink_appends_nothing_behind_an_unreadable_row(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, last_row: bytes, integrity_error: str
) -> None:
    """Refuse an event whose predecessor cannot be read, by name, and leave the log as it is.

    The status keeps that name apart from what is wrong with the retained rows, and the log of
    the server has it too.
    """
    contract = policy_contract()
    audit_path = tmp_path / "studio-audit.jsonl"
    audit_sink = contract["JsonlAuditSink"](audit_path)
    event = contract["AuditEvent"](
        action="studio.simulate.run",
        route="/api/simulate",
        principal_id="operator-7",
        decision="allow",
        reason="authorized",
    )
    audit_sink.record(event)
    with audit_path.open("ab") as log:
        log.write(last_row)
    before = audit_path.read_bytes()

    with pytest.raises(contract["AuditSinkError"], match="append failed"):
        audit_sink.record(event)

    assert caplog.messages == ["Studio audit log refuses events: AuditLastRowUnreadable"]
    assert audit_path.read_bytes() == before
    with pytest.raises(contract["AuditSinkError"], match="export failed"):
        audit_sink.export_recent()
    status = audit_sink.status()
    assert (status.healthy, status.integrity_verified) == (False, False)
    assert (status.last_error, status.integrity_error) == (
        "AuditLastRowUnreadable",
        integrity_error,
    )

    audit_path.write_bytes(before.splitlines(keepends=True)[0])
    audit_sink.record(event)
    assert (audit_sink.status().healthy, audit_sink.status().last_error) == (True, None)
    assert audit_sink.status().retained_event_count == 2
