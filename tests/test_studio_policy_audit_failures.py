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
