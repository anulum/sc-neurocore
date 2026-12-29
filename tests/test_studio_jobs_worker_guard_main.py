# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Worker lifetime guard entry point

"""Reject malformed guard invocations and stop the group when custody is lost.

Every guard here is the real module in its own interpreter. Guards that may
signal a group always run inside a dedicated session created for the test, so
they can never reach the test runner's own process group.
"""

from __future__ import annotations

import signal
import subprocess
import sys
import time

from sc_neurocore.studio.platform.jobs_ledger_supervisor import supervisor_identity
from sc_neurocore.studio.platform.jobs_process_protocol import _process_worker_environment
from tools.host_limits import time_limit

GUARD = "sc_neurocore.studio.platform.jobs_worker_guard"


def _run(code: str, *, new_session: bool) -> subprocess.CompletedProcess[str]:
    """Run a program in a worker's environment and return what it printed and how it ended."""
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        env=_process_worker_environment(),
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
        f"        runpy.run_module({GUARD!r}, run_name='__main__')\n"
        "    except SystemExit as exited:\n"
        "        codes.append(exited.code)\n"
        "print(codes)\n"
    )
    completed = _run(program, new_session=True)
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "[2, 2, 2, 2]"


def test_arming_requires_a_dedicated_session_leader() -> None:
    """A worker that does not lead its own group refuses before spawning a guard."""
    program = (
        f"from {GUARD} import arm_worker_guard\n"
        "try:\n"
        "    arm_worker_guard('supervisor')\n"
        "except ValueError as refused:\n"
        "    print(refused)\n"
    )
    completed = _run(program, new_session=False)
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "Worker guard requires a dedicated session leader."


def test_guard_stops_its_group_when_the_supervisor_is_already_gone() -> None:
    """A guard started for a dead supervisor kills the whole group at once."""
    program = (
        "import os, subprocess, sys, time\n"
        f"subprocess.Popen([sys.executable, '-m', {GUARD!r}, sys.argv[1], str(os.getpgrp())])\n"
        "time.sleep(60)\n"
    )
    leader = subprocess.Popen(
        [sys.executable, "-c", program, _dead_identity()],
        env=_process_worker_environment(),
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
    supervisor = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    program = (
        "import sys, time\n"
        f"from {GUARD} import arm_worker_guard\n"
        "arm_worker_guard(sys.argv[1])\n"
        "print('armed', flush=True)\n"
        "time.sleep(60)\n"
    )
    leader = subprocess.Popen(
        [sys.executable, "-c", program, supervisor_identity(supervisor.pid)],
        env=_process_worker_environment(),
        start_new_session=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert leader.stdout is not None
        assert leader.stdout.readline().strip() == "armed"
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
        if leader.stdout is not None:
            leader.stdout.close()


def test_guard_stops_group_after_supervisor_metadata_stays_unknown() -> None:
    """A real guard waits its deadline, then kills the group on unknown metadata.

    A same-UID test cannot hide the supervisor's proc entry after a successful
    initial probe. Only that later liveness result is injected; the guard,
    deadline, process group and SIGKILL remain real.
    """
    guard_program = (
        "import sys\n"
        f"import {GUARD} as guard\n"
        "real_probe = guard.supervisor_is_alive\n"
        "observations = 0\n"
        "def probe(identity):\n"
        "    global observations\n"
        "    observations += 1\n"
        "    return real_probe(identity) if observations == 1 else None\n"
        "guard.supervisor_is_alive = probe\n"
        "sys.argv = ['guard', sys.argv[1], sys.argv[2]]\n"
        "raise SystemExit(guard.main())\n"
    )
    leader_program = (
        "import os, subprocess, sys, time\n"
        f"subprocess.Popen([sys.executable, '-c', {guard_program!r}, "
        "sys.argv[1], str(os.getpgrp())])\n"
        "time.sleep(60)\n"
    )
    leader = subprocess.Popen(
        [sys.executable, "-c", leader_program, supervisor_identity()],
        env=_process_worker_environment(),
        start_new_session=True,
    )
    try:
        started = time.monotonic()
        assert leader.wait(timeout=time_limit(300)) == -signal.SIGKILL
        assert time.monotonic() - started >= 1.0  # expires: the guard waits this long
    finally:
        if leader.poll() is None:
            leader.kill()
            leader.wait(timeout=time_limit(300))
