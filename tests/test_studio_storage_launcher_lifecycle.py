# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — the launcher service stops when asked and never outlives its test

"""Bind how a test-started launcher service stops and where its sockets live.

The service must stop on SIGTERM even when the process that started it handed
down a mask blocking that signal; a service that does not stop is killed and the
failure reported; a service ends when the thread that started it ends; and its
sockets fit the Unix path limit under any temporary folder.
"""

from __future__ import annotations

import io
import os
import shutil
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from tests.ending_process import process_ending_after
from tests.studio_storage_launcher_support import (
    BASE_NAME,
    LONGEST_SOCKET_SUFFIX,
    UNIX_SOCKET_PATH_LIMIT,
    Launcher,
    launcher_base,
    short_root,
    shutdown,
    start,
)
from tools.host_limits import time_limit

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="the launcher runs on Linux only")

_ROOT = Path(__file__).resolve().parents[1]


def _blocked_signals(pid: int) -> int:
    """Return the blocked-signal mask of a process, read from ``/proc``."""
    for line in Path(f"/proc/{pid}/status").read_text(encoding="ascii").splitlines():
        if line.startswith("SigBlk:"):
            return int(line.split()[1], 16)
    raise AssertionError(f"no SigBlk line for process {pid}")


def _gone(pid: int, seconds: float) -> bool:
    """Return whether a process has ended (or is a zombie) within a time.

    A process that ends between the open and the read of its ``/proc`` entry makes the
    read fail with ``ESRCH`` (``ProcessLookupError``); that, too, means it is gone.
    """
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            state = (
                Path(f"/proc/{pid}/stat").read_text(encoding="ascii").rsplit(")", 1)[1].split()[0]
            )
        except (FileNotFoundError, ProcessLookupError):
            return True
        if state == "Z":
            return True
        time.sleep(0.05)
    return False


def test_a_process_that_vanishes_during_the_read_counts_as_gone() -> None:
    """A process that ends between the open and the read of its entry ended, and is no error."""
    with process_ending_after(io.open) as process:
        assert _gone(process, time_limit(60.0))


def _in_a_child(script: str, **environment: str) -> subprocess.CompletedProcess[str]:
    """Run a script that imports the launcher support in a process of its own."""
    paths = os.pathsep.join([str(_ROOT), str(_ROOT / "src")])
    return subprocess.run(
        [sys.executable, "-B", "-c", textwrap.dedent(script)],
        cwd=_ROOT,
        env={**os.environ, **environment, "PYTHONPATH": paths},
        capture_output=True,
        text=True,
        timeout=time_limit(600),
        check=False,
    )


_MAKE_A_BASE = """
    from tests.studio_storage_launcher_support import launcher_base, short_root
    print(short_root())
    with launcher_base() as base:
        print(base)
"""


def test_the_service_stops_on_sigterm_although_its_starter_blocked_it() -> None:
    """A mask blocking SIGTERM and SIGINT, handed down at start, does not keep the service running."""
    handled = {signal.SIGTERM, signal.SIGINT}
    previous = signal.pthread_sigmask(signal.SIG_BLOCK, handled)
    try:
        with launcher_base() as base:
            launcher = start(base)
            signal.pthread_sigmask(signal.SIG_SETMASK, previous)
            blocked = _blocked_signals(launcher.process.pid)
            shutdown(launcher, timeout=time_limit(300))
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, previous)
    assert blocked & ((1 << (signal.SIGTERM - 1)) | (1 << (signal.SIGINT - 1))) == 0
    assert launcher.process.returncode == 0


def test_a_launcher_that_ignores_sigterm_is_killed_and_reported() -> None:
    """The stop does not wait forever and does not leave the process running."""
    process = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
            "print('ready', flush=True); time.sleep(600)",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert process.stdout is not None
    assert process.stdout.readline() == b"ready\n"
    stubborn = Launcher(process, Path("unused.sock"), Path("unused-spool"))
    with pytest.raises(AssertionError, match="did not stop on SIGTERM within 0.5 s and was killed"):
        shutdown(stubborn, timeout=0.5)  # expires: the program ignores the signal
    assert process.returncode == -signal.SIGKILL
    assert process.stdout.closed and process.stderr is not None and process.stderr.closed


def test_a_started_launcher_ends_when_its_starter_dies() -> None:
    """A test process killed outright takes its launcher with it."""
    script = textwrap.dedent(
        """
        import sys, time
        from tests.studio_storage_launcher_support import launcher_base, start
        with launcher_base() as base:
            launcher = start(base)
            print(launcher.process.pid, base, flush=True)
            time.sleep(600)
        """
    )
    starter = subprocess.Popen(
        [sys.executable, "-c", script],
        cwd=_ROOT,
        env={**os.environ, "PYTHONPATH": os.pathsep.join([str(_ROOT), str(_ROOT / "src")])},
        stdout=subprocess.PIPE,
    )
    assert starter.stdout is not None
    pid, base = starter.stdout.readline().decode().split(maxsplit=1)
    service = int(pid)
    try:
        assert not _gone(service, 0.2)
        starter.kill()
        starter.wait(timeout=time_limit(300))
        assert _gone(service, 10.0), f"launcher {service} outlived the process that started it"
    finally:
        # The killed starter could not remove its base folder.
        shutil.rmtree(base.strip(), ignore_errors=True)
        starter.stdout.close()


def test_the_base_lies_under_the_temporary_folder_when_it_is_short() -> None:
    """A short temporary folder is used as it is.

    The short folder is the one this run already has, not a folder made below it,
    so the test holds when that folder is exactly as long as the room.
    """
    short = short_root()
    # A runtime folder that also fits, and differs from the temporary folder: only
    # a short_root that tries the temporary folder first returns ``short``. "/" is
    # never written to: the base is made in ``short``, or the assertion fails first.
    made = _in_a_child(_MAKE_A_BASE, TMPDIR=str(short), XDG_RUNTIME_DIR="/")
    assert made.returncode == 0, made.stderr
    root, base = made.stdout.splitlines()
    assert Path(root) == Path(base).parent == short
    assert len(os.fsencode(base + LONGEST_SOCKET_SUFFIX)) < UNIX_SOCKET_PATH_LIMIT


def test_a_long_temporary_folder_gives_way_to_the_runtime_folder(tmp_path: Path) -> None:
    """Under a temporary folder too long for the sockets, the user's runtime folder is used.

    The runtime folder is the short folder this run already has, not a folder made
    below it, so the test holds when that folder is exactly as long as the room.
    """
    runtime = short_root()
    long_folder = tmp_path / ("x" * 60)
    long_folder.mkdir()
    made = _in_a_child(_MAKE_A_BASE, TMPDIR=str(long_folder), XDG_RUNTIME_DIR=str(runtime))
    assert made.returncode == 0, made.stderr
    root, base = made.stdout.splitlines()
    assert Path(root) == Path(base).parent == runtime
    assert len(os.fsencode(base + LONGEST_SOCKET_SUFFIX)) < UNIX_SOCKET_PATH_LIMIT


def test_no_short_folder_is_refused_with_the_length_that_fits(tmp_path: Path) -> None:
    """Without a folder short enough, the run is told how short TMPDIR must be."""
    long_folder = tmp_path / ("x" * 60)
    long_folder.mkdir()
    refused = _in_a_child(_MAKE_A_BASE, TMPDIR=str(long_folder), XDG_RUNTIME_DIR=str(long_folder))
    room = UNIX_SOCKET_PATH_LIMIT - 1 - len(BASE_NAME) - len(LONGEST_SOCKET_SUFFIX)
    assert refused.returncode == 1
    assert f"AssertionError: no temporary folder of at most {room} bytes" in refused.stderr


def test_the_longest_socket_path_is_the_grant_endpoint_of_a_generation() -> None:
    """The reserve counts the spool, a job, a generation and the grant endpoint's name."""
    assert LONGEST_SOCKET_SUFFIX == "/spool/sj_" + "0" * 16 + "/" + "0" * 32 + "/grant.sock"
    assert len(BASE_NAME) == len("/scl") + 8


def test_the_child_asks_to_be_killed_with_its_starter() -> None:
    """The child requests SIGKILL on the starter's end and continues while the starter lives."""
    child = _in_a_child(
        """
        import ctypes, os
        from tests.studio_storage_launcher_support import end_with_starter
        end_with_starter(os.getppid())
        asked = ctypes.c_int()
        PR_GET_PDEATHSIG = 2
        assert ctypes.CDLL(None).prctl(PR_GET_PDEATHSIG, ctypes.byref(asked)) == 0
        print(asked.value)
        """
    )
    assert child.returncode == 0, child.stderr
    assert int(child.stdout) == signal.SIGKILL


def test_a_child_whose_starter_already_ended_exits() -> None:
    """A starter gone before the request leaves nobody to stop the child, so it exits."""
    child = _in_a_child(
        """
        import os
        from tests.studio_storage_launcher_support import end_with_starter
        end_with_starter(os.getppid() + 1)
        print("went on")
        """
    )
    assert (child.returncode, child.stdout) == (70, ""), child.stderr


def test_a_child_that_cannot_ask_to_end_with_its_starter_exits() -> None:
    """A refused request is not ignored: the child exits instead of running unguarded.

    The child first gives up the right to make this request: it loads a filter with which the
    system answers every later ``prctl`` with ``EPERM``.
    """
    child = _in_a_child(
        """
        import ctypes, os, platform, struct
        from tests.studio_storage_launcher_support import end_with_starter

        number = {"x86_64": 157, "aarch64": 167}[platform.machine()]
        steps = [
            (0x20, 0, 0, 0),  # read the number of the system call
            (0x15, 0, 1, number),  # another one than prctl goes past the next step
            (0x06, 0, 0, 0x00050000 | 1),  # answer with EPERM
            (0x06, 0, 0, 0x7FFF0000),  # let it through
        ]
        program = ctypes.create_string_buffer(b"".join(struct.pack("HBBI", *step) for step in steps))

        class Filter(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ushort), ("steps", ctypes.c_void_p)]

        loaded = Filter(len(steps), ctypes.addressof(program))
        prctl = ctypes.CDLL(None, use_errno=True).prctl
        prctl.argtypes = [ctypes.c_int, *[ctypes.c_ulong] * 4]
        PR_SET_SECCOMP, PR_SET_NO_NEW_PRIVS, FILTER = 22, 38, 2
        assert prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) == 0
        assert prctl(PR_SET_SECCOMP, FILTER, ctypes.addressof(loaded), 0, 0) == 0
        print("the filter is loaded", flush=True)
        end_with_starter(os.getppid())
        print("went on")
        """
    )
    assert (child.returncode, child.stdout) == (70, "the filter is loaded\n"), child.stderr


def test_without_prctl_the_child_continues() -> None:
    """Off Linux there is no request to make; the stop on SIGTERM remains."""
    child = _in_a_child(
        """
        import importlib, sys
        from tests import studio_storage_launcher_support as support
        sys.platform = "a system without prctl"
        importlib.reload(support).end_with_starter(1)
        print("went on")
        """
    )
    assert (child.returncode, child.stdout) == (0, "went on\n"), child.stderr
