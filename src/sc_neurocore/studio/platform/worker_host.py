# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Runtime requirements shared by Studio and its workers

"""Check the execution host, and say how long a step of a worker's start may take on it."""

import os
import time

from sc_neurocore.studio.platform.jobs_ledger_supervisor import supervisor_identity

#: What a step of a worker's start may take at least, in seconds, also on a host that has
#: just started the worker itself in no time.
LEAST_START_SECONDS = 3.0

#: How many times longer than the worker's own start such a step may take. With 8 workers
#: at a time on a host whose load was four times its processors, no guard took four times
#: as long as its worker (400 starts, half of them measured for coverage).
START_ALLOWANCE_FACTOR = 10.0


class WorkerStartLate(RuntimeError):
    """A step of a worker's start did not end in the time that the host was given for it."""


def require_worker_host() -> None:
    """Refuse Studio execution before creating state on a non-POSIX host."""
    if os.name != "posix":
        raise RuntimeError("Studio workers require POSIX resource limits and process groups.")


def worker_start_allowance() -> float:
    """Return how long the host may take to start one more interpreter for this process.

    The measure is the host's own: the time from the start of this process to this call,
    as the kernel recorded it. A busy host was slow with this process too, and gets
    :data:`START_ALLOWANCE_FACTOR` times as long for the next one. A process that waits for
    something else first asks before that wait, which says nothing about a start.

    Returns
    -------
    float
        Seconds, never fewer than :data:`LEAST_START_SECONDS`, which is also the answer
        where the start of the process cannot be read.
    """
    started = int(supervisor_identity().rsplit(":", 1)[-1])
    if started == 0:
        return LEAST_START_SECONDS
    age = time.clock_gettime(time.CLOCK_BOOTTIME) - started / os.sysconf("SC_CLK_TCK")
    return max(LEAST_START_SECONDS, START_ALLOWANCE_FACTOR * age)
