# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio scratch job root lifecycle tests

"""A Studio without a configured job root removes its scratch root when its process exits.

An unconfigured job root is scratch, private to the process that made it: no later
process reconciles it. These tests build the Studio app in a real child process with
a private temporary directory and look at that directory after the child has exited.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from types import FrameType
from typing import Literal

import pytest

from sc_neurocore.studio.platform.jobs_activity import JobActivity
from sc_neurocore.studio.platform.jobs_manager import StudioJobManager
from sc_neurocore.studio.platform.jobs_models import StudioJobRefused
from tools.host_limits import time_limit

ROOT = Path(__file__).resolve().parents[1]
SCRATCH_PREFIX = "sc-neurocore-studio-jobs-"

#: Builds the Studio app and prints how many scratch roots the temporary directory holds.
CHILD = (
    "import pathlib, tempfile\n"
    "from sc_neurocore.studio.app import create_app\n"
    "create_app()\n"
    f"print(len(list(pathlib.Path(tempfile.gettempdir()).glob('{SCRATCH_PREFIX}*'))))\n"
)


def _run_child(temporary: Path, job_root: Path | None) -> subprocess.CompletedProcess[str]:
    """Build the Studio app in a child process whose temporary directory is ``temporary``.

    Parameters
    ----------
    temporary : Path
        The child's temporary directory (``TMPDIR``).
    job_root : Path or None
        The configured job root, or ``None`` for none.

    Returns
    -------
    subprocess.CompletedProcess
        The child's exit status and output: the number of scratch roots while it ran.
    """
    env = {key: value for key, value in os.environ.items() if key != "SC_NEUROCORE_STUDIO_JOB_ROOT"}
    env["TMPDIR"] = str(temporary)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT / "src"), env.get("PYTHONPATH")]))
    if job_root is not None:
        env["SC_NEUROCORE_STUDIO_JOB_ROOT"] = str(job_root)
    return subprocess.run(
        [sys.executable, "-c", CHILD],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=time_limit(1800),
        check=False,
    )


def _scratch_roots(temporary: Path) -> list[Path]:
    """Return the scratch job roots in a temporary directory.

    Parameters
    ----------
    temporary : Path
        The directory to look in.

    Returns
    -------
    list of Path
        The scratch roots it holds.
    """
    return sorted(temporary.glob(f"{SCRATCH_PREFIX}*"))


def test_an_unconfigured_root_is_removed_when_its_process_exits(tmp_path: Path) -> None:
    """The scratch root exists while its process runs and is gone after it exits."""
    temporary = tmp_path / "tmp"
    temporary.mkdir()
    result = _run_child(temporary, job_root=None)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().splitlines()[-1] == "1"
    assert _scratch_roots(temporary) == []


def test_a_configured_root_is_kept_when_its_process_exits(tmp_path: Path) -> None:
    """A configured root is durable: it outlives the process, and no scratch root is made."""
    temporary = tmp_path / "tmp"
    temporary.mkdir()
    job_root = tmp_path / "jobs"
    result = _run_child(temporary, job_root=job_root)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().splitlines()[-1] == "0"
    assert job_root.is_dir()
    assert any(job_root.iterdir())
    assert _scratch_roots(temporary) == []


def test_only_the_process_that_made_a_scratch_root_removes_it(tmp_path: Path) -> None:
    """A forked child inherits the exit handler; the guard makes it leave the root alone."""
    activity = JobActivity()

    root = tmp_path / f"{SCRATCH_PREFIX}guarded"
    root.mkdir()
    (root / "ledger").write_text("records", encoding="utf-8")
    activity.remove_scratch(root, os.getpid() + 1, set())
    assert (root / "ledger").is_file()
    activity.remove_scratch(root, os.getpid(), set())
    assert not root.exists()


def test_normal_exit_reaps_supervised_work_before_removing_scratch(tmp_path: Path) -> None:
    """An active worker and guard exit during scratch cleanup without a late ledger error."""
    temporary = tmp_path / "tmp"
    temporary.mkdir()
    task_file = tmp_path / "exit_observation.py"
    task_file.write_text(
        "import os, time\n"
        "from pathlib import Path\n"
        "def run(context, payload):\n"
        "    marker = Path(payload['observed'])\n"
        "    temporary = marker.with_suffix('.tmp')\n"
        "    temporary.write_text(str(os.getpid()))\n"
        "    temporary.replace(marker)\n"
        "    time.sleep(60)\n"
        "    return {}\n",
        encoding="utf-8",
    )
    # Register before importing the app, so this observation runs after its normal exit handlers.
    child = """
import atexit, json, sys, time
from pathlib import Path
def observe_shutdown():
    print(json.dumps({"members_before": members, "group_stopped": group_is_gone(worker_pid),
                      "stopped_before_removal": stopped_before_removal,
                      "scratch_exists": manager.root.exists()}), flush=True)
atexit.register(observe_shutdown)
from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform.jobs_process_state import group_is_gone, group_survivors
manager = create_app().state.studio_job_manager
marker = Path(sys.argv[1])
job = manager.submit_process_task(kind="analysis", owner="operator", request_id=None,
      task_path="exit_observation:run", payload={"observed": str(marker)}, timeout_seconds=float(sys.argv[2]))
deadline = time.monotonic() + float(sys.argv[2])
while not marker.exists() and time.monotonic() < deadline:
    time.sleep(0.02)
worker_pid = int(marker.read_text())
members = group_survivors(worker_pid)
assert worker_pid in members and len(members) >= 2
assert manager.record(job.job_id).status == "running"
stopped_before_removal = []
def observe_removal(event, args):
    if event == "shutil.rmtree" and Path(args[0]) == manager.root:
        stopped_before_removal.append(group_is_gone(worker_pid))
sys.addaudithook(observe_removal)
"""
    env = {k: v for k, v in os.environ.items() if k != "SC_NEUROCORE_STUDIO_JOB_ROOT"}
    env["TMPDIR"] = str(temporary)
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(tmp_path), str(ROOT / "src"), env.get("PYTHONPATH")])
    )
    result = subprocess.run(
        [sys.executable, "-c", child, str(tmp_path / "worker-pid"), str(time_limit(300))],
        env=env,
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=time_limit(600),
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "Exception in thread" not in result.stderr, result.stderr
    assert "Traceback" not in result.stderr, result.stderr
    observed = json.loads(result.stdout.splitlines()[-1])
    assert observed["stopped_before_removal"] == [True]
    assert observed["group_stopped"]
    assert not observed["scratch_exists"]
    assert _scratch_roots(temporary) == []


def test_cleanup_waits_for_admission_and_signals_a_late_worker(tmp_path: Path) -> None:
    """An admitted job may still register its worker after shutdown closes admissions."""
    root = tmp_path / "scratch"
    root.mkdir()
    activity = JobActivity()
    stop = threading.Event()
    release = threading.Event()
    touched = root / "worker-finished"

    def finish_work() -> None:
        if release.wait(time_limit(300)) and stop.is_set():
            touched.write_text("finished", encoding="utf-8")

    worker = threading.Thread(target=finish_work)
    with activity.submission():
        activity.remove_scratch(
            root,
            os.getpid(),
            set(),
            timeout=0,  # expires: nothing is waited for
        )
        assert root.is_dir()
        with pytest.raises(StudioJobRefused), activity.submission():
            pytest.fail("Shutdown admitted another job")
        activity.track(worker, stop)
        worker.start()
    try:
        activity.remove_scratch(
            root,
            os.getpid(),
            set(),
            timeout=0.01,  # expires: the worker is held
        )
        assert root.is_dir()
        assert stop.is_set()
    finally:
        release.set()
        worker.join(time_limit(300))
    assert touched.read_text(encoding="utf-8") == "finished"
    activity.remove_scratch(
        root,
        os.getpid(),
        {"uncertain-job"},
        timeout=0,  # expires: nothing is waited for
    )
    assert root.is_dir()
    activity.remove_scratch(root, os.getpid(), set(), timeout=0)  # expires: nothing is waited for
    assert not root.exists()
    activity.remove_scratch(root, os.getpid(), set(), timeout=0)  # expires: nothing is waited for


def test_cleanup_reports_a_missing_root_if_another_owner_reuses_its_name(tmp_path: Path) -> None:
    """Propagate the failed removal without deleting a replacement owner's results."""
    activity = JobActivity()
    root = tmp_path / "scratch"
    replacement = tmp_path / "replacement"
    replacement.mkdir()
    (replacement / "result").write_bytes(b"completed")
    previous_profile = sys.getprofile()

    def publish_replacement(
        frame: FrameType,
        event: Literal["call", "return", "c_call", "c_return", "c_exception"],
        arg: object,
    ) -> None:
        """Rename a real directory after the failed lookup, before the caller checks the path."""
        if previous_profile is not None:
            previous_profile(frame, event, arg)
        if event == "c_exception" and arg is os.lstat and replacement.exists():
            replacement.rename(root)

    with pytest.raises(FileNotFoundError) as failure:
        sys.setprofile(publish_replacement)
        try:
            activity.remove_scratch(root, os.getpid(), set())
        finally:
            sys.setprofile(previous_profile)
    assert Path(failure.value.filename) == root
    assert (root / "result").read_bytes() == b"completed"


def test_scratch_cleanup_handles_a_concurrently_removed_child(tmp_path: Path) -> None:
    """Observe filesystem removal when another action moves a child out of scratch."""
    root = tmp_path / "scratch"
    root.mkdir()
    child_file = root / "worker-output"
    child_file.write_text("result", encoding="utf-8")
    moved = tmp_path / child_file.name
    child = """
import json, os, sys
from pathlib import Path
from sc_neurocore.studio.platform.jobs_activity import JobActivity

path, moved = map(Path, sys.argv[1:])

def move_before_unlink(event, args):
    if event == "os.remove" and Path(os.fsdecode(args[0])).name == path.name:
        path.rename(moved)

sys.addaudithook(move_before_unlink)
try:
    JobActivity().remove_scratch(path.parent, os.getpid(), set())
except FileNotFoundError:
    refused = True
else:
    refused = False
print(json.dumps({"refused": refused, "root_exists": path.parent.is_dir()}))
"""
    result = subprocess.run(
        [sys.executable, "-c", child, str(child_file), str(moved)],
        cwd=ROOT,
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join(
                filter(None, [str(ROOT / "src"), os.environ.get("PYTHONPATH")])
            ),
        },
        capture_output=True,
        text=True,
        timeout=time_limit(600),
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert moved.read_text(encoding="utf-8") == "result"
    # Python 3.13 and later continue when a child vanishes during rmtree.
    propagates = sys.version_info < (3, 13)
    assert json.loads(result.stdout) == {"refused": propagates, "root_exists": propagates}


def test_scratch_survives_while_the_worker_registration_closes_its_ledger() -> None:
    """Even a completed process job needs its root until its registration thread exits."""
    manager = StudioJobManager(
        root=None, allowed_kinds=frozenset({"analysis"}), default_timeout_seconds=time_limit(120)
    )
    closing = threading.Event()
    release = threading.Event()
    registration: list[threading.Thread] = []
    ledger = manager._ledger
    close_code = type(ledger).close.__code__
    previous_profile = threading.getprofile()

    def observe_close(
        frame: FrameType,
        event: Literal["call", "return", "c_call", "c_return", "c_exception"],
        arg: object,
    ) -> None:
        """Hold the registration thread at entry to the real ledger close."""
        if previous_profile is not None:
            previous_profile(frame, event, arg)
        if (
            event != "call"
            or frame.f_code is not close_code
            or frame.f_locals.get("self") is not ledger
        ):
            return
        thread = threading.current_thread()
        if thread.name.startswith("studio-register-"):
            registration.append(thread)
            closing.set()
            release.wait(time_limit(300))

    threading.setprofile(observe_close)
    try:
        job = manager.submit_process_task(
            kind="analysis",
            owner="operator",
            request_id=None,
            task_path="tests.studio_job_tasks:process_echo_task",
            payload={"value": 7},
        )
        assert closing.wait(time_limit(300))
        assert manager.wait(job.job_id, time_limit(300)).status == "completed"
        assert manager.status().unreaped_workers == ()
        manager._activity.remove_scratch(
            manager.root,
            os.getpid(),
            manager._unreaped_workers,
            timeout=0.5,  # expires: the registration is held
        )
        assert registration[0].is_alive()
        assert manager.root.is_dir()
        # Read from a fresh connection while registration still holds its own.
        manager._ledger.close()
        assert manager.record(job.job_id).status == "completed"
    finally:
        threading.setprofile(previous_profile)
        release.set()
        for thread in registration:
            thread.join(time_limit(300))
        manager.close()
        manager._activity.remove_scratch(
            manager.root, os.getpid(), manager._unreaped_workers, timeout=time_limit(300)
        )
    assert not registration[0].is_alive()
    assert not manager.root.exists()
