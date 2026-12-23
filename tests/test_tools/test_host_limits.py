# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the time limits that follow the host

"""Hold the rule by which the tools bound a command, on given hosts and on this one."""

from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tools.host_limits import CEILING_SECONDS, Host, this_host, time_limit

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("processors", [1, 2, 4, 24, 96])
def test_a_host_with_a_free_processor_gets_the_reference(processors: int) -> None:
    """A small host is not given less time than a large one.

    Parameters
    ----------
    processors : int
        The usable processors of the host.
    """
    for load in (0.0, processors / 2, float(processors)):
        assert time_limit(360, host=Host(processors, load)) == 360


@pytest.mark.parametrize(
    ("processors", "load", "expected"), [(12, 60.0, 1800.0), (4, 6.0, 540.0), (1, 3.0, 1080.0)]
)
def test_waiting_tasks_widen_the_limit(processors: int, load: float, expected: float) -> None:
    """The limit grows with the tasks that share one processor.

    Parameters
    ----------
    processors : int
        The usable processors of the host.
    load : float
        Its one-minute load average.
    expected : float
        The limit for a reference of 360 seconds.
    """
    assert time_limit(360, host=Host(processors, load)) == expected


def test_no_limit_is_above_the_ceiling() -> None:
    """The four hours are a policy: no load goes beyond them, nor beyond a lower ceiling."""
    crowded = Host(1, 1000.0)
    assert CEILING_SECONDS == 4 * 60 * 60
    assert time_limit(60, host=crowded) == CEILING_SECONDS
    assert time_limit(60, host=crowded, ceiling=900) == 900
    assert time_limit(CEILING_SECONDS, host=Host(1, 0.0)) == CEILING_SECONDS
    with pytest.raises(ValueError, match="above the ceiling"):
        time_limit(CEILING_SECONDS + 1, host=crowded)


@pytest.mark.parametrize("wrong", [0, -1, math.nan, math.inf])
def test_a_time_that_is_no_time_is_refused(wrong: float) -> None:
    """Neither the reference nor the ceiling may be missing, negative or endless.

    Parameters
    ----------
    wrong : float
        A value that bounds nothing.
    """
    with pytest.raises(ValueError, match="the reference must be"):
        time_limit(wrong)
    with pytest.raises(ValueError, match="the ceiling must be"):
        time_limit(1, ceiling=wrong)


@pytest.mark.parametrize(
    ("processors", "load"), [(0, 1.0), (-1, 1.0), (1, -0.5), (1, math.nan), (1, math.inf)]
)
def test_a_host_that_cannot_exist_is_refused(processors: int, load: float) -> None:
    """A wrong reading must not become a limit of zero or none.

    Parameters
    ----------
    processors : int
        The processors of the reading.
    load : float
        The load of the reading.
    """
    with pytest.raises(ValueError, match="no host has"):
        Host(processors, load)


def test_this_host_is_read_and_not_assumed() -> None:
    """The reading names the processors and the load of the machine that runs the test."""
    host = this_host()
    assert 1 <= host.processors <= (os.cpu_count() or 1)
    assert host.pressure >= 1
    assert time_limit(10) >= 10


@pytest.mark.skipif(not hasattr(os, "sched_setaffinity"), reason="the platform has no affinity")
def test_a_process_bound_to_one_processor_counts_one() -> None:
    """A process that may use one processor waits for that one, however many the host has."""
    program = (
        "import os\n"
        "os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})\n"
        "from tools.host_limits import this_host\n"
        "print(this_host().processors)\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", program],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT)},
        capture_output=True,
        text=True,
        check=True,
        timeout=time_limit(60),
    )
    assert done.stdout.strip() == "1"
