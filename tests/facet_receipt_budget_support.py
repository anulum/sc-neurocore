# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The time budget of the recorder's real-process tests

"""The one rule by which the recorder's real-process tests bound a command.

A test of the recorder starts real processes. It times a baseline command on the
host it runs on and derives from that time how long a bounded command may take
and how often a waiting thread looks. The rule lives here so that it has one
definition and its own tests. What it knows of the host comes from
``tools.host_limits``, which bounds the commands of the tools.

The budget is the baseline times a fixed factor, widened by the host's load. The
factor does not depend on the number of processors: an earlier form multiplied
by one plus the processor count, which gave a host with four processors a fifth
of the margin of the 24-processor host the tests were qualified on, and a hosted
runner timed out on a command that had not hung. The factor is the one that
earlier form gave on that reference host.
"""

from __future__ import annotations

import math

from tools.host_limits import CEILING_SECONDS, Host, this_host

BUDGET_FACTOR = 25
BUDGET_CEILING_SECONDS = CEILING_SECONDS


def usable_processors() -> int:
    """Return the number of processors this process may run on.

    Returns
    -------
    int
        The processors of this host, as an evidence record states them.
    """
    return this_host().processors


def _require_time(value: float, what: str) -> None:
    if not (math.isfinite(value) and value > 0):
        raise ValueError(f"the {what} must be a positive, finite time in seconds, got {value!r}")


def command_budget(
    baseline: float, *, ceiling: float = BUDGET_CEILING_SECONDS, host: Host | None = None
) -> float:
    """Return how long a bounded command may take on a host.

    Parameters
    ----------
    baseline : float
        The measured time of the test's baseline command, in seconds.
    ceiling : float, default=BUDGET_CEILING_SECONDS
        The most the budget may be, in seconds.
    host : Host | None, default=None
        The host to ask for. The host of this process, read now, by default.

    Returns
    -------
    float
        The baseline times the fixed factor times the host's pressure, and at
        most the ceiling.

    Raises
    ------
    ValueError
        If the baseline or the ceiling is not a positive, finite time.
    """
    _require_time(baseline, "measured baseline")
    _require_time(ceiling, "budget ceiling")
    return min(ceiling, baseline * BUDGET_FACTOR * (host or this_host()).pressure)


def poll_interval(baseline: float) -> float:
    """Return how long a waiting thread sleeps between two looks.

    Parameters
    ----------
    baseline : float
        The measured time of the test's baseline command, in seconds.

    Returns
    -------
    float
        The baseline divided by the fixed factor.

    Raises
    ------
    ValueError
        If the baseline is not a positive, finite time.
    """
    _require_time(baseline, "measured baseline")
    return baseline / BUDGET_FACTOR


__all__ = [
    "BUDGET_CEILING_SECONDS",
    "BUDGET_FACTOR",
    "command_budget",
    "poll_interval",
    "usable_processors",
]
