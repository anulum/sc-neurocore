# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Working folders of stopped workers

"""A worker's unfinished files go with its processes and never before them.

Real managers start real workers. The workers write into both working folders
and then end in every way a job can end.
"""

from __future__ import annotations

import json
import logging
import os
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path

import pytest

from sc_neurocore.studio.platform.jobs import StudioJobContext, StudioJobManager
from sc_neurocore.studio.platform.jobs_models import STUDIO_SCRATCH_DIR, STUDIO_TEMPORARY_DIR
from sc_neurocore.studio.platform.jobs_process_state import group_survivors
from sc_neurocore.studio.platform.jobs_worker_scratch import (
    clear_worker_scratch,
    worker_temporary_directory,
)
from tests.studio_jobs_support import job_interpreter
from tools.host_limits import time_limit

TASK = "tests.test_studio_jobs_worker_scratch:leave_unfinished_files"


def leave_unfinished_files(
    context: StudioJobContext, payload: Mapping[str, object]
) -> dict[str, object]:
    """Write into both working folders inside a real worker, then end as asked."""
    staging = Path(tempfile.mkdtemp(dir=context.scratch_directory()))
    (staging / "output").write_bytes(b"unfinished recording")
    tool = Path(tempfile.mkdtemp(prefix="tool_"))
    (tool / "netlist.v").write_text("module unfinished;")
    context.write_artifact("temporary.txt", tempfile.gettempdir())
    ending = payload["ending"]
    if ending == "locked":
        staging.chmod(0o500)
        tool.chmod(0o500)
    if ending == "failed":
        raise ValueError("the task gave up")
    if ending == "killed":
        os.kill(os.getpid(), signal.SIGKILL)
    ready = context.recording_output_path("ready.pending")
    ready.write_text(str(os.getpid()), encoding="ascii")
    ready.replace(context.recording_output_path("ready"))
    if ending == "waiting":
        time.sleep(600)
    return {"ending": ending}


@pytest.fixture
def manager(tmp_path: Path) -> Iterator[StudioJobManager]:
    """Own one durable job root for the test."""
    owned = _manager(tmp_path / "jobs")
    yield owned
    owned.close()


def _manager(root: Path) -> StudioJobManager:
    """Open the job root the way a starting Studio does."""
    return StudioJobManager(
        root=root,
        allowed_kinds=frozenset({"analysis"}),
        default_timeout_seconds=time_limit(600.0),
    )


def _submit(manager: StudioJobManager, ending: str, timeout: float | None = None) -> str:
    """Start one real worker and return its job identifier."""
    return manager.submit_process_task(
        kind="analysis",
        owner="owner",
        request_id=None,
        task_path=TASK,
        payload={"ending": ending},
        timeout_seconds=timeout,
    ).job_id


def _until(condition: Callable[[], bool], reference: float = 30.0) -> None:
    """Wait for a condition as long as this host may need for it."""
    deadline = time.monotonic() + time_limit(reference)
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.01)


def _folders(work: Path) -> tuple[Path, Path]:
    """Name both working folders of the job in ``work``."""
    return work / STUDIO_SCRATCH_DIR, worker_temporary_directory(work)


@pytest.mark.parametrize(
    ("ending", "status"),
    [("completed", "completed"), ("failed", "failed"), ("killed", "failed")],
)
def test_a_worker_that_ends_leaves_only_its_finished_files(
    manager: StudioJobManager, ending: str, status: str
) -> None:
    """Keep the artefact and the job's own records, whatever the worker left."""
    job = _submit(manager, ending)

    assert manager.wait(job, timeout_seconds=time_limit(60.0)).status == status

    work = manager.root / job
    scratch, temporary = _folders(work)
    assert not scratch.exists()
    assert not temporary.exists()
    assert (work / "temporary.txt").read_text() == str(temporary)
    assert (work / ".studio_process_payload.json").is_file()


def test_a_cancelled_worker_leaves_no_unfinished_file(manager: StudioJobManager) -> None:
    """Remove both folders before the job is reported as cancelled."""
    job = _submit(manager, "waiting")
    work = manager.root / job
    _until((work / "ready").is_file)
    scratch, temporary = _folders(work)
    assert [path.read_bytes() for path in scratch.glob("*/output")] == [b"unfinished recording"]
    assert len(list(temporary.glob("tool_*/netlist.v"))) == 1
    assert scratch.stat().st_mode & 0o777 == temporary.stat().st_mode & 0o777 == 0o700

    manager.cancel(job)

    assert manager.wait(job, timeout_seconds=time_limit(30.0)).status == "cancelled"
    assert not scratch.exists()
    assert not temporary.exists()
    assert (work / "ready").is_file()


def test_a_worker_past_its_deadline_leaves_no_folder(manager: StudioJobManager) -> None:
    """The temporary folder exists before the worker runs, so any deadline shows it."""
    job = _submit(manager, "waiting", timeout=0.2)  # expires: this worker never ends by itself

    assert manager.wait(job, timeout_seconds=time_limit(30.0)).status == "timed_out"
    assert not any(folder.exists() for folder in _folders(manager.root / job))


def test_a_worker_that_cannot_start_leaves_no_folder(tmp_path: Path) -> None:
    """Remove the prepared folder when the interpreter vanished under a running Studio."""
    interpreter = tmp_path / "python"
    interpreter.symlink_to(sys.executable)
    script = """
import json, os, sys
from pathlib import Path
from sc_neurocore.studio.platform.jobs import StudioJobManager
from sc_neurocore.studio.platform.jobs_worker_scratch import worker_temporary_directory
os.unlink(sys.executable)
manager = StudioJobManager(root=Path(sys.argv[1]), allowed_kinds=frozenset({'analysis'}),
    default_timeout_seconds=float(sys.argv[3]))
job = manager.submit_process_task(kind='analysis', owner='owner', request_id=None,
    task_path=sys.argv[2], payload={'ending': 'completed'}).job_id
record = manager.wait(job, timeout_seconds=float(sys.argv[3]))
print(json.dumps([record.status, record.error, worker_temporary_directory(manager.root / job).exists()]))
manager.close()
"""
    answer = subprocess.run(
        [str(interpreter), "-c", script, str(tmp_path / "jobs"), TASK, str(time_limit(600.0))],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, sys.path))},
        capture_output=True,
        text=True,
        timeout=time_limit(60.0),
        check=True,
    )
    status, error, left = json.loads(answer.stdout)
    assert status == "failed"
    assert error.startswith("Studio worker could not start: [Errno 2]")
    assert left is False


def test_a_folder_that_resists_is_reported_and_removed_later(
    manager: StudioJobManager, caplog: pytest.LogCaptureFixture
) -> None:
    """Complete the job, name it in the log and let reconciliation finish the removal."""
    with caplog.at_level(logging.WARNING):
        job = _submit(manager, "locked")
        assert manager.wait(job, timeout_seconds=time_limit(60.0)).status == "completed"
    folders = _folders(manager.root / job)
    (staging,), (tool,) = (tuple(folder.iterdir()) for folder in folders)
    assert (staging / "output").read_bytes() == b"unfinished recording"
    assert (tool / "netlist.v").read_text() == "module unfinished;"
    assert [
        record.getMessage()
        for record in caplog.records
        if record.name == clear_worker_scratch.__module__
    ] == [f"Studio could not remove the working files of job {job}"] * 2

    staging.chmod(0o700)
    tool.chmod(0o700)
    manager.reconcile()

    assert not any(folder.exists() for folder in folders)


def test_purging_a_job_removes_a_folder_that_resisted_before(manager: StudioJobManager) -> None:
    """Take the temporary folder along, because no record names it after the purge."""
    job = _submit(manager, "locked")
    assert manager.wait(job, timeout_seconds=time_limit(60.0)).status == "completed"
    folders = _folders(manager.root / job)
    for folder in folders:
        for entry in folder.iterdir():
            entry.chmod(0o700)

    assert manager.purge_terminal_record(job).job_id == job

    assert not any(folder.exists() for folder in folders)
    assert not (manager.root / job).exists()
    assert manager.list_records() == ()


def test_without_a_temporary_directory_the_folder_is_in_that_of_the_job(tmp_path: Path) -> None:
    """A process that may not write a byte finds none, and the folder is removed all the same."""
    script = """
import json, resource, sys, tempfile
from pathlib import Path
from sc_neurocore.studio.platform.jobs_worker_scratch import (
    clear_worker_scratch, worker_temporary_directory)
work = Path(sys.argv[1])
_, most = resource.getrlimit(resource.RLIMIT_FSIZE)
resource.setrlimit(resource.RLIMIT_FSIZE, (0, most))
folder = worker_temporary_directory(work)
folder.mkdir()
(folder / 'tool').mkdir()
clear_worker_scratch(work)
resource.setrlimit(resource.RLIMIT_FSIZE, (most, most))
print(json.dumps([str(folder), folder.exists(), str(worker_temporary_directory(work))]))
"""
    work = tmp_path / "sj_0123456789abcdef"
    work.mkdir()
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, sys.path))}
    answer = subprocess.run(
        [sys.executable, "-c", script, str(work)],
        env={**environment, "TMPDIR": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=time_limit(60.0),
        check=False,
    )
    assert answer.returncode == 0, answer.stderr
    assert json.loads(answer.stdout) == [
        str(work / STUDIO_TEMPORARY_DIR),
        False,
        str(tmp_path / f"sc-neurocore-studio-{work.name}"),
    ]


def test_a_link_in_place_of_a_folder_is_never_followed(tmp_path: Path) -> None:
    """Refuse to remove what a link in the job directory points to."""
    work, other = tmp_path / "sj_0123456789abcdef", tmp_path / "other"
    work.mkdir()
    other.mkdir()
    (other / "kept").write_text("kept")
    (work / STUDIO_SCRATCH_DIR).symlink_to(other, target_is_directory=True)

    clear_worker_scratch(work)

    assert (other / "kept").read_text() == "kept"


def test_folders_outlive_a_dead_supervisor_until_the_worker_is_gone(tmp_path: Path) -> None:
    """Keep the files of a group that still exists and remove them after its end."""
    script = """
import threading
m = StudioJobManager(root=Path(sys.argv[1]), allowed_kinds=frozenset({'analysis'}),
    default_timeout_seconds=float(sys.argv[3]))
m.submit_process_task(kind='analysis', owner='owner', request_id=None,
    task_path=sys.argv[2], payload={'ending': 'waiting'})
threading.Event().wait(float(sys.argv[3]))
"""
    root = tmp_path / "jobs"
    group: int | None = None
    with job_interpreter(script, str(root), TASK, str(time_limit(600.0))) as child:
        try:
            _until(lambda: child.poll() is None and any(root.glob("sj_*/ready")))
            (ready,) = root.glob("sj_*/ready")
            group = int(ready.read_text())
            assert os.getpgid(group) == group
            folders = _folders(ready.parent)
            # A stopped group cannot end by itself, not even through its guard.
            os.killpg(group, signal.SIGSTOP)
            child.kill()
            child.wait(timeout=time_limit(10.0))

            starting = _manager(root)
            (decision,) = starting.last_reconciliation
            assert decision.status == "interrupted"
            assert all(folder.is_dir() for folder in folders)

            os.killpg(group, signal.SIGKILL)
            _until(lambda: not group_survivors(group))
            starting.reconcile()
            assert not any(folder.exists() for folder in folders)
            starting.close()
        finally:
            if group is not None and group_survivors(group):
                os.killpg(group, signal.SIGKILL)


def test_a_second_manager_leaves_a_running_job_alone(manager: StudioJobManager) -> None:
    """Opening the same root again removes nothing that a live worker uses."""
    job = _submit(manager, "waiting")
    work = manager.root / job
    _until((work / "ready").is_file)

    second = _manager(manager.root)
    try:
        assert all(folder.is_dir() for folder in _folders(work))
    finally:
        second.close()
        manager.cancel(job)
    assert manager.wait(job, timeout_seconds=time_limit(30.0)).status == "cancelled"
