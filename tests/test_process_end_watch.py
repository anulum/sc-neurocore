# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the report of a test process that does not end

"""Run real test processes that end, or are held by a thread or an exit function after their last test."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.process_end_watch import LIMIT_VARIABLE
from tools.host_limits import time_limit

ROOT = Path(__file__).resolve().parents[1]

_CASES = {
    "nothing": "def test_passes():\n    assert True\n",
    "thread": """
import threading

def wait_for_nobody():
    threading.Event().wait()

def test_leaves_a_thread():
    threading.Thread(target=wait_for_nobody).start()
""",
    "exit function": """
import atexit
import threading

def wait_at_the_end():
    threading.Event().wait()

def test_leaves_an_exit_function():
    atexit.register(wait_at_the_end)
""",
}


def _run(folder: Path, case: str, limit: float) -> subprocess.CompletedProcess[str]:
    """Run one test file in a process of its own with the plugin and nothing else of this suite."""
    module = folder / "test_case.py"
    module.write_text(_CASES[case], encoding="utf-8")
    environment = dict(os.environ, PYTHONPATH=str(ROOT), **{LIMIT_VARIABLE: str(limit)})
    command = [sys.executable, "-m", "pytest", "-q", "-c", os.devnull, "--rootdir", str(folder)]
    command += ["-p", "no:cacheprovider", "-p", "tests.process_end_watch", str(module)]
    return subprocess.run(
        command,
        cwd=folder,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=time_limit(300),
    )


def test_a_process_that_ends_is_left_alone(tmp_path: Path) -> None:
    """The clock ends with the process and changes neither its status nor its output."""
    done = _run(tmp_path, "nothing", time_limit(300))
    assert (done.returncode, done.stderr) == (0, "")
    assert "1 passed" in done.stdout


@pytest.mark.parametrize(
    ("case", "waiting"), [("thread", "wait_for_nobody"), ("exit function", "wait_at_the_end")]
)
def test_a_process_that_stays_names_what_holds_it(tmp_path: Path, case: str, waiting: str) -> None:
    """All tests passed, and the process still ends with status 1 and the stack that held it."""
    held = _run(tmp_path, case, 2.0)
    assert "1 passed" in held.stdout
    assert held.returncode == 1
    assert "Timeout (0:00:02)!" in held.stderr
    assert 'test_case.py", line' in held.stderr and f"in {waiting}" in held.stderr
