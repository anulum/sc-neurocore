# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio worker registration under a process limit

"""Exercise the manager in a disposable interpreter with a real thread budget."""

REGISTRATION_LIMIT = """
import json
import os
import resource
import signal
import subprocess
import sys
import threading
from pathlib import Path

from sc_neurocore.studio.platform.jobs import StudioJobManager

manager = StudioJobManager(root=Path(sys.argv[1]), allowed_kinds=frozenset({"compiler"}),
                           default_timeout_seconds=15.0)
restricted = sys.argv[2] == "restricted"
children = []
denied = []
budget = resource.getrlimit(resource.RLIMIT_NPROC)

def individual_signals_only(event, args):
    # Interpreter policy permits observation and individual cleanup but no
    # group delivery. The worker must still exist when the manager reports it.
    if event == "os.killpg" and args[1]:
        denied.append((args[0], args[1]))
        raise PermissionError("group signals disabled by interpreter policy")

def limit_after_launch(frame, event, value):
    if event != "return" or frame.f_code is not subprocess.Popen.__init__.__code__:
        return
    child = frame.f_locals["self"]
    if child.pid is None or os.getpgid(child.pid) != child.pid:
        return
    children.append(child)
    sys.setprofile(None)
    if restricted:
        # Hold the child before closing the grant pipe can make it exit on EOF.
        os.kill(child.pid, signal.SIGSTOP)
        pid, status = os.waitpid(child.pid, os.WUNTRACED)
        assert pid == child.pid and os.WIFSTOPPED(status)
    resource.setrlimit(resource.RLIMIT_NPROC, (0, budget[1]))

if restricted:
    sys.addaudithook(individual_signals_only)
threading.setprofile(limit_after_launch)
try:
    job = manager.submit_process_task(kind="compiler", owner="operator", request_id=None,
        task_path="tests.studio_job_tasks:process_sleep_task", payload={"seconds": 10.0})
    record = manager.wait(job.job_id, timeout_seconds=30.0)
    child, = children
    assert child.stdin is not None and child.stdin.closed
    assert denied == ([(child.pid, signal.SIGTERM), (child.pid, signal.SIGKILL)] if restricted else [])
    if restricted:
        os.kill(child.pid, 0)
    print(json.dumps(dict(status=record.status, error=record.error, alive=child.poll() is None)))
finally:
    threading.setprofile(None)
    resource.setrlimit(resource.RLIMIT_NPROC, budget)
    for child in children:
        if child.poll() is None:
            child.kill()
        child.wait(timeout=10)
"""
