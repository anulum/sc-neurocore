# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tell a desktop backend that still starts from one that stands still

"""Tell a backend that still starts from one that stands still.

How long a start takes is decided by the computer: the first start after a boot reads
hundreds of megabytes, and another program may hold the disk meanwhile. A fixed time for the
whole start therefore ends healthy starts on slow computers. What a start may not do is
stand still, and the operating system counts what a process has done.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

_STATE, _MAJOR_FAULTS, _USER_TICKS, _SYSTEM_TICKS = 0, 9, 11, 12


@dataclass(frozen=True, slots=True)
class ProcessWork:
    """What the operating system has counted for one process.

    Attributes
    ----------
    state : str
        One letter: ``R`` runs, ``S`` waits, ``D`` waits for a disk, ``T`` is stopped.
    ticks : int
        Clock ticks of processor time.
    read_bytes : int
        Bytes that had to come from a disk, 0 where the system does not tell.
    major_faults : int
        Pages of memory that had to come from a disk.
    """

    state: str
    ticks: int
    read_bytes: int
    major_faults: int


def _bytes_from_disk(pid: int) -> int:
    """Return what a process had to read from a disk, 0 where the system does not tell."""
    try:
        with open(f"/proc/{pid}/io", encoding="ascii") as counters:
            return int(dict(line.split(": ") for line in counters)["read_bytes"])
    except OSError:
        return 0


def process_work(pid: int) -> ProcessWork | None:
    """Read the counters of one process.

    Parameters
    ----------
    pid : int
        Process to look at.

    Returns
    -------
    ProcessWork | None
        The counters now, or None when there is no such process.
    """
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8", errors="replace") as stat:
            fields = stat.read().rpartition(")")[2].split()
    except OSError:
        return None
    return ProcessWork(
        state=fields[_STATE],
        ticks=int(fields[_USER_TICKS]) + int(fields[_SYSTEM_TICKS]),
        read_bytes=_bytes_from_disk(pid),
        major_faults=int(fields[_MAJOR_FAULTS]),
    )


class StartupProgress:
    """Give a start as much time as it needs while its process gets on.

    Parameters
    ----------
    pid : int
        Process to watch, started just now.
    still_seconds : float
        How long it may do nothing before the start is given up.
    """

    def __init__(self, pid: int, still_seconds: float) -> None:
        self._pid = pid
        self._still_seconds = still_seconds
        self._began = self._looked = self._advanced = time.monotonic()
        self._work = process_work(pid)

    @property
    def still_seconds(self) -> float:
        """Return how long the process may do nothing."""
        return self._still_seconds

    @property
    def elapsed(self) -> float:
        """Return how many seconds the start has taken so far."""
        return time.monotonic() - self._began

    def remaining(self) -> float:
        """Look at the process and return how much longer it may stand still.

        Work that was done since the last look counts from that look on. A watcher that was
        held up itself therefore never adds its own pause to the time of the process.

        Returns
        -------
        float
            Seconds until the start is given up, zero or less when that time has come.
        """
        now = time.monotonic()
        work = process_work(self._pid)
        if work is not None and self._work is not None:
            before = (self._work.ticks, self._work.read_bytes, self._work.major_faults)
            if (work.ticks, work.read_bytes, work.major_faults) != before:
                self._advanced = self._looked
        self._work = work or self._work
        self._looked = now
        return self._advanced + self._still_seconds - now

    def describe(self) -> str:
        """Return what the process had done when it was looked at last, for the log.

        Returns
        -------
        str
            Time, state, processor time in ticks, megabytes and pages read from a disk.
        """
        work = self._work
        if work is None:
            return f"after {self.elapsed:.1f} s, process {self._pid} was never seen"
        return (
            f"after {self.elapsed:.1f} s, state {work.state}, {work.ticks} ticks of processor "
            f"time, {work.read_bytes / 1e6:.1f} MB and {work.major_faults} pages read from disk, "
            f"no progress for {self._looked - self._advanced:.1f} s"
        )


__all__ = ["ProcessWork", "StartupProgress", "process_work"]
