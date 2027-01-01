# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Worker lifetime guard entry point

"""Check the worker guard from startup through the collection of its group.

Every guard here is the real module in its own interpreter. Guards that may
signal a group always run inside a dedicated group created for the test, so
they can never reach the test runner's own process group.
"""

from __future__ import annotations

from contextlib import closing
import json
import os
from pathlib import Path
import resource
import select
import signal
import subprocess
import sys
import time

import pytest

from sc_neurocore.studio.platform.jobs_ledger import StudioJobLedger
from sc_neurocore.studio.platform.jobs_ledger_supervisor import supervisor_identity
from sc_neurocore.studio.platform.jobs_process_state import group_survivors
from sc_neurocore.studio.platform.jobs_reaper import reap_process_group
from sc_neurocore.studio.platform.jobs_shared_admission import SharedJobAdmission
from sc_neurocore.studio.platform.jobs_worker_registration import start_worker_registration
from tests.studio_worker_guard_support import GUARD_MODULE, WORKER_MODULE, runs
from tools.host_limits import time_limit


def _worker_environment() -> dict[str, str]:
    """Resolve the entry point in the checkout under test, including in a source tree."""
    return {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}


def _run(code: str, *, new_session: bool) -> subprocess.CompletedProcess[str]:
    """Run a program in a worker's environment and return what it printed and how it ended."""
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        env=_worker_environment(),
        start_new_session=new_session,
        text=True,
        timeout=time_limit(600),
        check=False,
    )


def _dead_identity() -> str:
    """Return the identity of a process that has ended."""
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    identity = supervisor_identity(child.pid)
    child.wait(timeout=time_limit(300))
    return identity


def test_malformed_invocations_refuse_before_any_signal() -> None:
    """Missing arguments, a foreign group or a group-leading guard exit with 2."""
    program = (
        "import os, runpy, sys\n"
        "cases = [[], ['supervisor', '-1'], ['supervisor', str(os.getpgrp() + 1)],\n"
        "         ['supervisor', str(os.getpid())]]\n"
        "codes = []\n"
        "for arguments in cases:\n"
        "    sys.argv = ['guard', *arguments]\n"
        "    try:\n"
        f"        runpy.run_module({GUARD_MODULE!r}, run_name='__main__')\n"
        "    except SystemExit as exited:\n"
        "        codes.append(exited.code)\n"
        "print(codes)\n"
    )
    completed = _run(program, new_session=True)
    assert completed.returncode == 0, completed.stderr
    assert completed.stderr == ""
    assert completed.stdout.strip() == "[2, 2, 2, 2]"


def test_arming_requires_a_dedicated_session_leader() -> None:
    """A worker that does not lead its own group refuses before spawning a guard."""
    program = (
        f"from {GUARD_MODULE} import arm_worker_guard\n"
        "try:\n"
        "    arm_worker_guard('supervisor')\n"
        "except ValueError as refused:\n"
        "    print(refused)\n"
    )
    completed = _run(program, new_session=False)
    assert completed.returncode == 0, completed.stderr
    assert completed.stderr == ""
    assert completed.stdout.strip() == "Worker guard requires a dedicated session leader."


def test_expired_allowance_collects_the_guard_before_a_retry() -> None:
    """An explicit deadline must bind even on a slow host and leave the owner free to retry."""
    program = (
        "import os, signal\n"
        f"from {GUARD_MODULE} import arm_worker_guard\n"
        "from sc_neurocore.studio.platform.jobs_ledger_supervisor import supervisor_identity\n"
        "from sc_neurocore.studio.platform import worker_host\n"
        "supervisor = supervisor_identity(os.getppid())\n"
        "for allowance in (0.0, worker_host.worker_start_allowance()):\n"
        "    try:\n"
        "        guard = arm_worker_guard(supervisor, allowance=allowance)\n"
        "    except worker_host.WorkerStartLate:\n"
        "        print('expired')\n"
        "    else:\n"
        "        with guard:\n"
        "            live = guard.poll() is None\n"
        "            print('armed', live and os.getpgid(guard.pid) == os.getpid())\n"
        "            guard.terminate()\n"
        "            print('collected', guard.wait() == -signal.SIGTERM)\n"
        "    try:\n"
        "        os.waitpid(-1, os.WNOHANG)\n"
        "    except ChildProcessError:\n"
        "        print('no children')\n"
    )
    completed = _run(program, new_session=True)
    assert completed.returncode == 0, completed.stderr
    assert completed.stderr == ""
    assert completed.stdout.splitlines() == [
        "expired",
        "no children",
        "armed True",
        "collected True",
        "no children",
    ]


def test_guard_stops_its_group_when_the_supervisor_is_already_gone() -> None:
    """A guard started for a dead supervisor kills the whole group at once."""
    program = (
        "import os, subprocess, sys\n"
        f"command = [sys.executable, '-m', {GUARD_MODULE!r}, sys.argv[1], str(os.getpgrp())]\n"
        "subprocess.run(command, check=True)\n"
    )
    leader = subprocess.Popen(
        [sys.executable, "-c", program, _dead_identity()],
        env=_worker_environment(),
        start_new_session=True,
    )
    try:
        assert leader.wait(timeout=time_limit(300)) == -signal.SIGKILL
    finally:
        if leader.poll() is None:
            leader.kill()
            leader.wait(timeout=time_limit(300))


def test_armed_guard_stops_its_group_when_a_live_supervisor_dies() -> None:
    """After a ready handshake, supervisor death kills the worker's group."""
    budget = time_limit(300)
    supervisor = subprocess.Popen(
        [sys.executable, "-c", "import sys; sys.stdin.buffer.read(1)"], stdin=subprocess.PIPE
    )
    program = (
        "import sys\n"
        f"from {GUARD_MODULE} import arm_worker_guard\n"
        "guard = arm_worker_guard(sys.argv[1])\n"
        "print('armed', flush=True)\n"
        "guard.wait()\n"
    )
    leader = subprocess.Popen(
        [sys.executable, "-c", program, supervisor_identity(supervisor.pid)],
        env=_worker_environment(),
        start_new_session=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert leader.stdout is not None
        assert select.select([leader.stdout], [], [], budget)[0]
        assert leader.stdout.readline().strip() == "armed"
        assert supervisor.poll() is None
        supervisor.kill()
        supervisor.wait(timeout=time_limit(300))
        stopped_at = time.monotonic()
        assert leader.wait(timeout=time_limit(300)) == -signal.SIGKILL
        assert time.monotonic() - stopped_at < time_limit(10.0)
    finally:
        for process in (leader, supervisor):
            if process.poll() is None:
                process.kill()
                process.wait(timeout=time_limit(300))
        if supervisor.stdin is not None:
            supervisor.stdin.close()
        if leader.stdout is not None:
            leader.stdout.close()


def test_guard_stops_group_after_supervisor_metadata_stays_unknown() -> None:
    """Exhaust the ready guard's descriptors while its supervisor is still running.

    The guard can signal the supervisor but cannot open its stat file. The
    one-second minimum is the guard's grace period. Only the upper bound
    for waiting on a busy host scales with load. Restore the guard's soft
    limit when main returns so the interpreter can shut down.
    """
    program = (
        "import resource, sys\n"
        f"from {GUARD_MODULE} import main\n"
        "original = resource.getrlimit(resource.RLIMIT_NOFILE)\n"
        "try:\n"
        "    raise SystemExit(main())\n"
        "finally:\n"
        "    resource.setrlimit(resource.RLIMIT_NOFILE, original)\n"
    )
    budget = time_limit(150)
    with subprocess.Popen(
        [sys.executable, "-c", "import signal; signal.pause()"], process_group=0
    ) as leader:
        try:
            with subprocess.Popen(
                [sys.executable, "-c", program, supervisor_identity(), str(leader.pid)],
                env=_worker_environment(),
                process_group=leader.pid,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            ) as guard:
                try:
                    assert guard.stdout is not None
                    assert select.select([guard.stdout], [], [], budget)[0]
                    assert guard.stdout.readline() == b"ready\n"
                    assert os.getpgid(guard.pid) == leader.pid
                    _, hard = resource.prlimit(guard.pid, resource.RLIMIT_NOFILE)
                    started = time.monotonic()
                    resource.prlimit(guard.pid, resource.RLIMIT_NOFILE, (0, hard))
                    assert leader.wait(timeout=budget) == -signal.SIGKILL
                    assert time.monotonic() - started >= 1.0  # expires: the guard's grace period
                    stdout, stderr = guard.communicate(timeout=budget)
                    assert guard.returncode == 1
                    assert stdout == stderr == b""
                finally:
                    if guard.poll() is None:
                        guard.kill()
        finally:
            if leader.poll() is None:
                leader.kill()


@pytest.mark.parametrize("valid", [True, False], ids=["simulation", "invalid-parameter-order"])
def test_guard_outlives_a_registered_worker_until_group_cleanup(
    tmp_path: Path, valid: bool
) -> None:
    """A real worker must deliver its result and exit cleanly without disarming the group.

    Parameters
    ----------
    tmp_path : Path
        Separate job ledger and work directory for one worker.
    valid : bool
        Use the simulated parameter name or give the worker an inconsistent order.
    """
    job_id = "sj_0000000000000001"
    job = tmp_path / job_id
    job.mkdir()
    request = job / "request.json"
    result = job / "result.json"
    request.write_text(
        json.dumps(
            {
                "analysis": "simulate",
                "payload": {
                    "equations": ["dv/dt = (1 - v) / tau"],
                    "params": {"tau": 10.0},
                    "init": {"v": 0.0},
                    "duration": 2.0,
                    "dt": 0.1,
                },
                "parameter_order": ["tau"] if valid else ["unknown"],
            }
        ),
        encoding="utf-8",
    )
    with closing(StudioJobLedger(root=tmp_path)) as ledger:
        SharedJobAdmission(ledger, max_concurrent=1, max_queued=0).admit(
            job_id=job_id,
            kind="analysis",
            actor="owner",
            workspace="default",
            request_id=None,
            idempotency_key=None,
            experiment_sha256=None,
            admission=None,
            execution_model="process",
        )
        ledger.transition(job_id, "running")
        checkout = Path(__file__).resolve().parents[1]
        command = [
            sys.executable,
            "-W",
            "error",
            "-m",
            WORKER_MODULE,
            "--supervisor",
            ledger.supervisor,
            "--task",
            "sc_neurocore.studio.api.analysis_jobs:execute_analysis_process_task",
            "--payload",
            str(request),
            "--result",
            str(result),
            "--work-dir",
            str(job),
            "--max-artifact-bytes",
            "1048576",
        ]
        with (
            request.open("rb") as inherited,
            subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
                pass_fds=(inherited.fileno(),),
                cwd=checkout,
                env=_worker_environment(),
            ) as worker,
        ):
            try:
                registration = start_worker_registration(ledger, job_id, worker, ledger.supervisor)
                budget = time_limit(150)
                registration.join(timeout=budget)
                assert not registration.is_alive()
                # The registration thread has written the grant and closed the pipe.
                worker.stdin = None
                stdout, stderr = worker.communicate(timeout=budget)
                assert worker.returncode == (0 if valid else 1), stderr
                receipt = json.loads(result.read_text(encoding="utf-8"))
                if valid:
                    assert receipt["status"] == "completed"
                    assert receipt["result"]["n_steps"] == 20
                else:
                    assert receipt["status"] == "failed"
                    assert receipt["error"] == "invalid_analysis_payload"
                    assert receipt["result"] == {}
                (guard,) = group_survivors(worker.pid)
                assert runs(guard, GUARD_MODULE)
                descriptors = Path(f"/proc/{guard}/fd")
                assert (descriptors / "0").samefile(os.devnull)
                assert (descriptors / "2").samefile(os.devnull)
                assert (descriptors / str(inherited.fileno())).resolve() != request.resolve()
                assert stdout == b""
                # An exception in Popen.__del__ does not change the interpreter's exit code.
                assert stderr == b""
            finally:
                assert reap_process_group(worker, owned_group_id=worker.pid).reaped
            assert group_survivors(worker.pid) == ()
