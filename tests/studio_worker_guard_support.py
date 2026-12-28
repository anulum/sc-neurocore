# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Signals for the lifetime guard of a Studio worker

"""Find the lifetime guard of a Studio worker, and signal it before it reports itself ready."""

from __future__ import annotations

from collections.abc import Callable
import fcntl
import os
import signal
import struct
import termios
import threading
import time

from tools.host_limits import time_limit

GUARD_MODULE = "sc_neurocore.studio.platform.jobs_worker_guard"
WORKER_MODULE = "sc_neurocore.studio.platform.process_worker"


def children(pid: int) -> list[int]:
    """Return the direct children of every thread of ``pid``."""
    found: list[int] = []
    try:
        tasks = os.listdir(f"/proc/{pid}/task")
    except FileNotFoundError:
        return found
    for task in tasks:
        try:
            with open(f"/proc/{pid}/task/{task}/children", encoding="ascii") as handle:
                found.extend(int(item) for item in handle.read().split())
        except FileNotFoundError:
            continue
    return found


def runs(pid: int, module: str) -> bool:
    """Return whether ``pid`` has executed ``python -m module``.

    A forked child shows its parent's command line until it executes, so only
    the exact ``-m`` argument pair identifies the new interpreter.
    """
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as handle:
            return b"\0-m\0" + module.encode() + b"\0" in handle.read()
    except (FileNotFoundError, ProcessLookupError):
        return False


def next_worker() -> Callable[[], int | None]:
    """Return a look-up of the next Studio worker that this process starts.

    The look-up answers ``None`` until the worker runs, and names the same worker afterwards.
    """
    earlier = set(children(os.getpid()))
    found: list[int] = []

    def worker() -> int | None:
        if not found:
            started = (pid for pid in children(os.getpid()) if pid not in earlier)
            found.extend(pid for pid in started if runs(pid, WORKER_MODULE))
        return found[0] if found else None

    return worker


class GuardInterrupter(threading.Thread):
    """Signal the first guard started under ``parent()`` the moment it appears.

    Parameters
    ----------
    parent : Callable[[], int | None]
        Look-up of the process that starts the guard, ``None`` while there is none.
    number : signal.Signals
        The signal that the guard gets.

    Attributes
    ----------
    guard : int | None
        The guard that got the signal, ``None`` if none appeared.
    """

    def __init__(self, parent: Callable[[], int | None], number: signal.Signals) -> None:
        super().__init__(daemon=True)
        self._parent = parent
        self._number = number
        self._halt = threading.Event()
        self.guard: int | None = None

    def run(self) -> None:
        """Signal the first lifetime guard that appears under the worker."""
        deadline = time.monotonic() + time_limit(30.0)
        while not self._halt.is_set() and time.monotonic() < deadline:
            owner = self._parent()
            for child in [] if owner is None else children(owner):
                if runs(child, GUARD_MODULE):
                    os.kill(child, self._number)
                    self.guard = child
                    return

    def finish(self) -> None:
        """Stop looking for a guard and wait for the thread to end."""
        self._halt.set()
        self.join(timeout=time_limit(10.0))


def guard_gone(pid: int) -> bool:
    """Return whether the process has ended, collected or not."""
    try:
        with open(f"/proc/{pid}/stat", encoding="ascii") as handle:
            return handle.read().rsplit(")", 1)[-1].split()[0] in {"Z", "X"}
    except FileNotFoundError:
        return True


def end_ready_guard(worker: int) -> None:
    """End the guard of a worker between its report and the moment the worker reads it.

    The worker stands still meanwhile, as it can on a busy host, so it finds a complete report
    of a guard that is no longer there.

    Parameters
    ----------
    worker : int
        Process that is about to start its guard.
    """
    deadline = time.monotonic() + time_limit(30.0)
    guards: list[int] = []
    while not guards:
        assert time.monotonic() < deadline, "The worker started no guard"
        guards = [child for child in children(worker) if runs(child, GUARD_MODULE)]
    os.kill(worker, signal.SIGSTOP)
    try:
        report = os.open(f"/proc/{guards[0]}/fd/1", os.O_RDONLY | os.O_NONBLOCK)
        try:
            written = 0
            while written < len(b"ready\n"):
                assert time.monotonic() < deadline, "The guard reported nothing"
                time.sleep(0.005)
                answer = fcntl.ioctl(report, termios.FIONREAD, bytes(struct.calcsize("i")))
                (written,) = struct.unpack("i", answer)
        finally:
            os.close(report)
        os.kill(guards[0], signal.SIGKILL)
        while not guard_gone(guards[0]):
            assert time.monotonic() < deadline, "The guard did not end"
            time.sleep(0.005)
    finally:
        os.kill(worker, signal.SIGCONT)
