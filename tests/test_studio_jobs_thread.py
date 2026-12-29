# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Studio job sandbox contract tests

"""Jobs on a thread: what the manager refuses, and how a job ends, is cancelled or runs out of time."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

fastapi = pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx")


from sc_neurocore.studio.platform.jobs import (
    StudioJobContext,
    StudioJobManager,
    StudioJobRejected,
)
from tools.host_limits import time_limit


def test_studio_job_manager_rejects_disallowed_job_kind(tmp_path: Path) -> None:
    """A manager takes only jobs of the kinds it was made for."""
    manager = StudioJobManager(
        root=tmp_path / "jobs",
        allowed_kinds=frozenset({"synthesis"}),
        default_timeout_seconds=time_limit(120),
    )

    with pytest.raises(StudioJobRejected, match="not allowed"):
        manager.submit(
            kind="training",
            owner="operator-1",
            request_id="req-1",
            task=lambda _context: {},
        )


def test_studio_job_manager_rejects_invalid_configuration(tmp_path: Path) -> None:
    """No kinds, no time and no room for an artefact are refused at the start."""
    with pytest.raises(ValueError, match="allowed job kind"):
        StudioJobManager(
            root=tmp_path / "jobs",
            allowed_kinds=frozenset(),
            default_timeout_seconds=time_limit(120),
        )
    with pytest.raises(ValueError, match="timeout"):
        StudioJobManager(
            root=tmp_path / "jobs",
            allowed_kinds=frozenset({"synthesis"}),
            default_timeout_seconds=0,  # expires: zero is refused
        )
    with pytest.raises(ValueError, match="artifact size"):
        StudioJobManager(
            root=tmp_path / "jobs",
            allowed_kinds=frozenset({"synthesis"}),
            default_timeout_seconds=time_limit(120),
            max_artifact_bytes=0,
        )


def test_studio_job_manager_rejects_oversized_artifacts(tmp_path: Path) -> None:
    """A job whose artefact is above the limit fails, and no file is left of it."""
    manager = StudioJobManager(
        root=tmp_path / "jobs",
        allowed_kinds=frozenset({"synthesis"}),
        default_timeout_seconds=time_limit(120),
        max_artifact_bytes=4,
    )

    def task(context: StudioJobContext) -> dict[str, object]:
        context.write_artifact("reports/result.txt", b"too-large")
        return {"unreachable": True}

    record = manager.submit(
        kind="synthesis",
        owner="operator-1",
        request_id="req-1",
        task=task,
    )
    completed = manager.wait(record.job_id, timeout_seconds=time_limit(300))

    assert completed.status == "failed"
    assert completed.error == "Studio job artifact exceeds configured size limit."
    assert completed.artifacts == ()
    assert not (tmp_path / "jobs" / record.job_id / "reports" / "result.txt").exists()


def test_studio_job_manager_rejects_non_positive_submit_timeout(tmp_path: Path) -> None:
    """A job that would have no time is refused."""
    manager = StudioJobManager(
        root=tmp_path / "jobs",
        allowed_kinds=frozenset({"synthesis"}),
        default_timeout_seconds=time_limit(120),
    )

    with pytest.raises(StudioJobRejected, match="timeout"):
        manager.submit(
            kind="synthesis",
            owner="operator-1",
            request_id="req-1",
            task=lambda _context: {},
            timeout_seconds=0,  # expires: zero is refused
        )


def test_studio_job_manager_cancel_finished_job_is_noop(tmp_path: Path) -> None:
    """To cancel a completed job changes neither its status nor its result."""
    manager = StudioJobManager(
        root=tmp_path / "jobs",
        allowed_kinds=frozenset({"synthesis"}),
        default_timeout_seconds=time_limit(120),
    )
    record = manager.submit(
        kind="synthesis",
        owner="operator-1",
        request_id="req-1",
        task=lambda _context: {"done": True},
    )
    completed = manager.wait(record.job_id, timeout_seconds=time_limit(300))

    cancelled = manager.cancel(record.job_id)

    assert completed.status == "completed"
    assert cancelled.status == "completed"
    assert cancelled.result == {"done": True}


def test_studio_job_manager_cancels_cooperative_job(tmp_path: Path) -> None:
    """A job that looks for the request to stop ends as cancelled."""
    manager = StudioJobManager(
        root=tmp_path / "jobs",
        allowed_kinds=frozenset({"training"}),
        default_timeout_seconds=time_limit(120),
    )

    def task(context: StudioJobContext) -> dict[str, object]:
        while not context.cancelled:
            time.sleep(0.01)
        context.check_cancelled()
        return {"unreachable": True}

    record = manager.submit(
        kind="training",
        owner="operator-1",
        request_id="req-1",
        task=task,
    )

    assert manager.cancel(record.job_id).status in {"cancelling", "cancelled"}
    completed = manager.wait(record.job_id, timeout_seconds=time_limit(300))
    assert completed.status == "cancelled"


def test_studio_job_manager_times_out_cooperative_job(tmp_path: Path) -> None:
    """A job that goes on past its limit ends as timed out, with the reason."""
    manager = StudioJobManager(
        root=tmp_path / "jobs",
        allowed_kinds=frozenset({"synthesis"}),
        default_timeout_seconds=0.05,  # expires: the job waits for its limit
    )

    def task(context: StudioJobContext) -> dict[str, object]:
        while not context.cancelled:
            time.sleep(0.01)
        context.check_cancelled()
        return {"unreachable": True}

    record = manager.submit(
        kind="synthesis",
        owner="operator-1",
        request_id="req-1",
        task=task,
    )
    completed = manager.wait(record.job_id, timeout_seconds=time_limit(300))

    assert completed.status == "timed_out"
    assert completed.error == "Studio job exceeded its timeout."
