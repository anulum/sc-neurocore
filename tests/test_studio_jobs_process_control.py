# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Studio job sandbox contract tests

"""Control commands, refusals, cancellation and expiry of real Studio worker processes."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

fastapi = pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx")


from sc_neurocore.studio.platform.jobs import (
    STUDIO_CONTROL_COMMAND_FILE,
    STUDIO_CONTROL_DIR,
    STUDIO_CONTROL_SEED_DIR,
    StudioJobArtifactUnavailable,
    StudioJobContext,
    StudioJobManager,
    StudioJobRejected,
)
from sc_neurocore.studio.platform.jobs_models import STUDIO_CONTROL_COMMAND_MAX_BYTES
from tools.host_limits import time_limit


def test_poll_control_command_consumes_pending_command_once(tmp_path: Path) -> None:
    """A pending control command is decoded and consumed exactly once."""
    work_dir = tmp_path / "ctrl-job"
    (work_dir / STUDIO_CONTROL_DIR).mkdir(parents=True)
    context = StudioJobContext(
        job_id="sj_ctrl",
        work_dir=work_dir,
        cancel_event=threading.Event(),
        max_artifact_bytes=4096,
    )
    assert context.poll_control_command() is None

    (work_dir / STUDIO_CONTROL_DIR / STUDIO_CONTROL_COMMAND_FILE).write_text(
        json.dumps({"action": "attach_weights"}), encoding="utf-8"
    )

    assert context.poll_control_command() == {"action": "attach_weights"}
    assert context.poll_control_command() is None

    command_path = work_dir / STUDIO_CONTROL_DIR / STUDIO_CONTROL_COMMAND_FILE
    command_path.write_bytes(b"x" * (STUDIO_CONTROL_COMMAND_MAX_BYTES + 1))
    with pytest.raises(ValueError, match="control command exceeds"):
        context.poll_control_command()
    assert not command_path.exists()


def test_read_control_seed_reports_missing_payload(tmp_path: Path) -> None:
    """Reading an absent control seed fails closed."""
    context = StudioJobContext(
        job_id="sj_ctrl",
        work_dir=tmp_path / "ctrl-job",
        cancel_event=threading.Event(),
        max_artifact_bytes=4096,
    )

    with pytest.raises(StudioJobArtifactUnavailable, match="control seed is unavailable"):
        context.read_control_seed("model.bin")


def test_read_control_seed_rejects_escaping_path(tmp_path: Path) -> None:
    """Reading a control seed whose path escapes the directory fails closed."""
    work_dir = tmp_path / "ctrl-job"
    (work_dir / STUDIO_CONTROL_SEED_DIR).mkdir(parents=True)
    context = StudioJobContext(
        job_id="sj_ctrl",
        work_dir=work_dir,
        cancel_event=threading.Event(),
        max_artifact_bytes=4096,
    )

    with pytest.raises(ValueError, match="escapes the control-seed directory"):
        context.read_control_seed("../escape.bin")


def test_read_control_seed_rejects_symlinked_seed_directory(tmp_path: Path) -> None:
    """Control seed reads reject symlinked reserved seed directories."""
    work_dir = tmp_path / "ctrl-job"
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    work_dir.mkdir()
    (work_dir / STUDIO_CONTROL_SEED_DIR).symlink_to(outside_dir, target_is_directory=True)
    (outside_dir / "model.bin").write_bytes(b"escape")
    context = StudioJobContext(
        job_id="sj_ctrl",
        work_dir=work_dir,
        cancel_event=threading.Event(),
        max_artifact_bytes=4096,
    )

    with pytest.raises(ValueError, match="escapes the control-seed directory"):
        context.read_control_seed("model.bin")


def test_send_control_command_rejects_terminal_job(tmp_path: Path) -> None:
    """Control commands are rejected for jobs that are not running."""
    manager = StudioJobManager(
        root=tmp_path / "jobs",
        allowed_kinds=frozenset({"compiler"}),
        default_timeout_seconds=time_limit(15),
    )
    record = manager.submit_process_task(
        kind="compiler",
        owner="operator",
        request_id="req-done",
        task_path="tests.studio_job_tasks:process_echo_task",
        payload={"model": "lif"},
    )
    completed = manager.wait(record.job_id, timeout_seconds=time_limit(20))
    assert completed.status == "completed"

    with pytest.raises(StudioJobRejected, match="not running"):
        manager.send_control_command(record.job_id, command={"action": "attach_weights"})


def test_send_control_command_delivers_to_running_job(tmp_path: Path) -> None:
    """Control commands and seeds are delivered into a running job's sandbox."""
    manager = StudioJobManager(
        root=tmp_path / "jobs",
        allowed_kinds=frozenset({"training"}),
        default_timeout_seconds=time_limit(15),
    )
    record = manager.submit_process_task(
        kind="training",
        owner="studio-training",
        request_id="req-run",
        task_path="tests.studio_job_tasks:process_sleep_task",
        payload={"seconds": 3.0},
    )
    deadline = time.monotonic() + time_limit(5)
    while manager.record(record.job_id).status != "running":
        if time.monotonic() >= deadline:
            pytest.fail("process job did not reach running state")
        time.sleep(0.02)

    work_dir = tmp_path / "jobs" / record.job_id
    with pytest.raises(StudioJobRejected, match="control command exceeds"):
        manager.send_control_command(
            record.job_id,
            command={"action": "attach_weights", "padding": "x" * STUDIO_CONTROL_COMMAND_MAX_BYTES},
            seed_inputs={"must_not_exist.bin": b"seed"},
        )
    assert not (work_dir / STUDIO_CONTROL_SEED_DIR / "must_not_exist.bin").exists()

    manager.send_control_command(
        record.job_id,
        command={"action": "attach_weights", "architecture_fingerprint": "a" * 64},
        seed_inputs={"model_state.pt": b"seed weights"},
    )

    command_path = work_dir / STUDIO_CONTROL_DIR / STUDIO_CONTROL_COMMAND_FILE
    seed_path = work_dir / STUDIO_CONTROL_SEED_DIR / "model_state.pt"
    assert json.loads(command_path.read_text())["action"] == "attach_weights"
    assert seed_path.read_bytes() == b"seed weights"


def test_studio_job_manager_rejects_invalid_process_inputs(tmp_path: Path) -> None:
    """Refuse a task path, payload, kind or limit that no worker could run."""
    manager = StudioJobManager(
        root=tmp_path / "jobs",
        allowed_kinds=frozenset({"compiler"}),
        default_timeout_seconds=time_limit(15),
    )

    with pytest.raises(StudioJobRejected, match="module:function"):
        manager.submit_process_task(
            kind="compiler",
            owner="operator-1",
            request_id="req-1",
            task_path="bad",
            payload={},
        )
    with pytest.raises(StudioJobRejected, match="module path"):
        manager.submit_process_task(
            kind="compiler",
            owner="operator-1",
            request_id="req-1",
            task_path="tests..bad:process_echo_task",
            payload={},
        )
    with pytest.raises(StudioJobRejected, match="function name"):
        manager.submit_process_task(
            kind="compiler",
            owner="operator-1",
            request_id="req-1",
            task_path="tests.studio_job_tasks:not-valid",
            payload={},
        )
    with pytest.raises(StudioJobRejected, match="JSON"):
        manager.submit_process_task(
            kind="compiler",
            owner="operator-1",
            request_id="req-1",
            task_path="tests.studio_job_tasks:process_echo_task",
            payload={"bad": object()},
        )
    with pytest.raises(StudioJobRejected, match="not allowed"):
        manager.submit_process_task(
            kind="training",
            owner="operator-1",
            request_id="req-1",
            task_path="tests.studio_job_tasks:process_echo_task",
            payload={},
        )
    with pytest.raises(StudioJobRejected, match="timeout"):
        manager.submit_process_task(
            kind="compiler",
            owner="operator-1",
            request_id="req-1",
            task_path="tests.studio_job_tasks:process_echo_task",
            payload={},
            timeout_seconds=0,  # expires: a job without time is refused
        )


def test_studio_job_manager_cancels_process_task(tmp_path: Path) -> None:
    """Stop a running worker on request and record the job as cancelled."""
    manager = StudioJobManager(
        root=tmp_path / "jobs",
        allowed_kinds=frozenset({"compiler"}),
        default_timeout_seconds=time_limit(15),
    )
    record = manager.submit_process_task(
        kind="compiler",
        owner="operator-1",
        request_id="req-1",
        task_path="tests.studio_job_tasks:process_sleep_task",
        payload={"seconds": 3},
    )

    assert manager.cancel(record.job_id).status == "cancelling"
    completed = manager.wait(record.job_id, timeout_seconds=time_limit(20))

    assert completed.status == "cancelled"


def test_studio_job_manager_times_out_process_task(tmp_path: Path) -> None:
    """End a worker that outlives its limit and name the limit as the reason."""
    manager = StudioJobManager(
        root=tmp_path / "jobs",
        allowed_kinds=frozenset({"compiler"}),
        default_timeout_seconds=0.05,  # expires: the task sleeps for three seconds
    )

    record = manager.submit_process_task(
        kind="compiler",
        owner="operator-1",
        request_id="req-1",
        task_path="tests.studio_job_tasks:process_sleep_task",
        payload={"seconds": 3},
    )
    completed = manager.wait(record.job_id, timeout_seconds=time_limit(20))

    assert completed.status == "timed_out"
    assert completed.error == "Studio job exceeded its timeout."


def test_studio_job_manager_rejects_missing_or_unknown_artifacts(tmp_path: Path) -> None:
    """Refuse artifact paths that escape, never existed or were removed."""
    manager = StudioJobManager(
        root=tmp_path / "jobs",
        allowed_kinds=frozenset({"compiler"}),
        default_timeout_seconds=time_limit(15),
    )
    record = manager.submit_process_task(
        kind="compiler",
        owner="operator-1",
        request_id="req-1",
        task_path="tests.studio_job_tasks:process_echo_task",
        payload={},
    )
    completed = manager.wait(record.job_id, timeout_seconds=time_limit(20))

    assert completed.status == "completed"
    with pytest.raises(KeyError):
        manager.read_artifact(record.job_id, "../escape.txt")
    with pytest.raises(KeyError):
        manager.read_artifact(record.job_id, "reports/missing.txt")

    (tmp_path / "jobs" / record.job_id / "reports" / "process-result.txt").unlink()
    with pytest.raises(StudioJobArtifactUnavailable, match="unavailable"):
        manager.read_artifact(record.job_id, "reports/process-result.txt")
