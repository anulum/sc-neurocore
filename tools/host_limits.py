# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Time limits that follow the host

"""Give a command a time limit that fits the host it runs on.

A limit stops a command that hangs. A fixed number of seconds also stops one
that only waits for its turn on a loaded host. The limit here starts from a
reference, the time that is ample on a host with a free processor, and grows
with the number of runnable tasks per processor. On Linux that number holds the
tasks that wait for a disk as well, so a busy disk widens the limit too.

``CEILING_SECONDS`` is a policy and no property of a host: no command of the
tools may run longer than four hours.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

CEILING_SECONDS = 4 * 60 * 60


@dataclass(frozen=True, slots=True)
class Host:
    """What a time limit takes from the host.

    Attributes
    ----------
    processors : int
        How many processors this process may use, at least one.
    load : float
        The one-minute load average, zero where the platform reports none.
    """

    processors: int
    load: float

    def __post_init__(self) -> None:
        """Refuse a host that no limit can be derived from."""
        if self.processors < 1 or not (math.isfinite(self.load) and self.load >= 0):
            raise ValueError(f"no host has {self.processors} processors and a load of {self.load}")

    @property
    def pressure(self) -> float:
        """Return the runnable tasks per usable processor, never below one."""
        return max(1.0, self.load / self.processors)


def this_host() -> Host:
    """Read the host that runs this process.

    Returns
    -------
    Host
        The processors in the scheduling affinity, or all of them where the
        platform has no affinity, and the one-minute load average.
    """
    affinity = getattr(os, "sched_getaffinity", None)
    average = getattr(os, "getloadavg", None)
    return Host(
        processors=len(affinity(0)) if affinity else os.cpu_count() or 1,
        load=average()[0] if average else 0.0,
    )


def time_limit(
    reference: float, *, host: Host | None = None, ceiling: float = CEILING_SECONDS
) -> float:
    """Return how long a command may take on a host.

    Parameters
    ----------
    reference : float
        Seconds that are ample on a host with a free processor.
    host : Host | None, default=None
        The host to ask for. The host of this process, read now, by default.
    ceiling : float, default=CEILING_SECONDS
        The most the limit may be, in seconds.

    Returns
    -------
    float
        The reference times the pressure of the host, at most the ceiling.

    Raises
    ------
    ValueError
        If the reference or the ceiling is not a positive, finite time, or if
        the reference is above the ceiling.
    """
    for name, value in (("reference", reference), ("ceiling", ceiling)):
        if not (math.isfinite(value) and value > 0):
            raise ValueError(
                f"the {name} must be a positive, finite time in seconds, got {value!r}"
            )
    if reference > ceiling:
        raise ValueError(f"the reference of {reference} s is above the ceiling of {ceiling} s")
    return min(ceiling, reference * (host or this_host()).pressure)
