# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Guard start-up failure cleanup

"""A guard that never becomes ready stops task start-up and leaves nothing behind.

The guard is the real module. It is stopped before its ready token, as a guard
that cannot be scheduled is, or killed before it, as by the out-of-memory
killer. A watcher thread signals it as soon as it appears; an attempt in
which the guard became ready first is detected and repeated.
"""

from __future__ import annotations

from contextlib import suppress
from pathlib import Path
import os
import signal
import subprocess
import sys

import pytest

from sc_neurocore.studio.platform.jobs import StudioJobManager
from sc_neurocore.studio.platform.jobs_ledger_supervisor import supervisor_identity
from sc_neurocore.studio.platform.jobs_process_state import group_survivors
from sc_neurocore.studio.platform.jobs_worker_refusals import HOST_TOO_BUSY
from tests.studio_worker_guard_support import (
    GUARD_MODULE,
    GuardInterrupter,
    guard_gone,
    next_worker,
)

from tools.host_limits import time_limit

ATTEMPTS = 20
REPOSITORY = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "number,message",
    [
        (signal.SIGSTOP, "Worker lifetime guard readiness timed out."),
        (signal.SIGKILL, "Worker lifetime guard failed to arm."),
    ],
)
def test_worker_refuses_to_start_without_a_ready_guard(
    number: signal.Signals, message: str
) -> None:
    """The worker raises and collects its guard; it never reports itself armed."""
    supervisor = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    program = (
        "import sys\n"
        f"from {GUARD_MODULE} import arm_worker_guard\n"
        "try:\n"
        "    arm_worker_guard(sys.argv[1])\n"
        "    print('armed', flush=True)\n"
        "except RuntimeError as refused:\n"
        "    print(refused, flush=True)\n"
    )
    try:
        for _ in range(ATTEMPTS):
            worker = subprocess.Popen(
                [sys.executable, "-c", program, supervisor_identity(supervisor.pid)],
                env={
                    **os.environ,
                    "PYTHONPATH": os.pathsep.join((str(REPOSITORY / "src"), str(REPOSITORY))),
                },
                start_new_session=True,
                stdout=subprocess.PIPE,
                text=True,
            )
            interrupter = GuardInterrupter(lambda: worker.pid, number)
            interrupter.start()
            output, _ = worker.communicate(timeout=time_limit(120.0))
            interrupter.finish()
            with suppress(ProcessLookupError):
                os.killpg(worker.pid, signal.SIGKILL)
            if output.strip() == "armed":
                continue
            assert output.strip() == message
            assert worker.returncode == 0
            assert interrupter.guard is not None and guard_gone(interrupter.guard)
            return
        pytest.fail("every guard became ready before it could be interrupted")
    finally:
        supervisor.kill()
        supervisor.wait(timeout=time_limit(10.0))


def test_supervisor_reaps_after_guard_start_failure(tmp_path: Path) -> None:
    """A stalled guard fails the job before task import and frees its capacity."""
    module = tmp_path / "guard_cleanup_probe.py"
    module.write_text(
        "from pathlib import Path\n"
        "Path(__file__).with_suffix('.imported').write_text('imported')\n"
        "def run(context, payload):\n"
        "    return {'unexpected_execution': True}\n"
    )
    previous = os.environ.get("PYTHONPATH")
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, (str(tmp_path), previous)))
    job_limit = time_limit(120)
    manager = StudioJobManager(
        root=tmp_path / "jobs",
        allowed_kinds=frozenset({"analysis"}),
        default_timeout_seconds=job_limit,
        max_concurrent_jobs=1,
        max_queued_jobs=0,
    )
    try:
        for _ in range(ATTEMPTS):
            worker = next_worker()
            interrupter = GuardInterrupter(worker, signal.SIGSTOP)
            interrupter.start()
            job = manager.submit_process_task(
                kind="analysis",
                owner="owner",
                request_id=None,
                task_path="guard_cleanup_probe:run",
                payload={},
            )
            record = manager.wait(job.job_id, job_limit + 1.0)
            interrupter.finish()
            if record.status == "completed":
                module.with_suffix(".imported").unlink()
                continue
            assert record.status == "failed"
            # The fault's own text is the record's private diagnostic; the
            # caller learns that the host had no time for the work.
            assert record.error == "Worker lifetime guard readiness timed out."
            assert record.public_error == HOST_TOO_BUSY
            assert not module.with_suffix(".imported").exists()
            assert interrupter.guard is not None and guard_gone(interrupter.guard)
            group = worker()
            assert group is not None and not group_survivors(group)
            assert manager.status().unreaped_workers == ()
            retry = manager.submit_process_task(
                kind="analysis",
                owner="owner",
                request_id=None,
                task_path="tests.studio_job_tasks:process_echo_task",
                payload={"retry": True},
            )
            assert manager.wait(retry.job_id, job_limit + 1.0).status == "completed"
            return
        pytest.fail("every guard became ready before it could be interrupted")
    finally:
        if previous is None:
            os.environ.pop("PYTHONPATH", None)
        else:
            os.environ["PYTHONPATH"] = previous
