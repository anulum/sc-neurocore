# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — time one Studio request may spend in its FPGA tools

"""Time that one request may spend in its FPGA tools, and what it says when that is gone.

Synthesis and place and route of one request share its time: a tool that ends early leaves
the rest to the next one. A tool that reaches a limit is stopped, and the refusal names the
limit that applied and the setting that raises it.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

from sc_neurocore.refusals import AuthoredRefusal


class ToolTimeUsedUp(AuthoredRefusal):
    """One tool reached a time limit; the text names the limit and its setting."""


@dataclass(frozen=True, slots=True)
class ToolTime:
    """Wall-clock time the tools of one request share.

    Attributes
    ----------
    seconds : float
        The whole time of the request.
    ends_at : float
        When it ends, on the clock of ``time.monotonic``.
    """

    seconds: float
    ends_at: float

    @classmethod
    def from_now(cls, seconds: float) -> ToolTime:
        """Return a time that begins at this moment.

        Parameters
        ----------
        seconds : float
            How long the tools may run together.

        Returns
        -------
        ToolTime
            The time, which goes on running whether a tool runs or not.
        """
        return cls(seconds=seconds, ends_at=time.monotonic() + seconds)

    def left(self) -> float:
        """Return the seconds left, 0 when the time is over."""
        return max(0.0, self.ends_at - time.monotonic())

    def refusal(self, tool: str) -> str:
        """Say that a tool was still running when the time was over.

        Parameters
        ----------
        tool : str
            Name of the tool that was stopped.

        Returns
        -------
        str
            The limit, and what raises it.
        """
        return (
            f"{tool} did not finish within the {_figure(self.seconds)} s this run may take. "
            "In the Studio the limit follows SC_NEUROCORE_STUDIO_JOB_TIMEOUT_SECONDS; "
            "a Python caller sets wall_seconds of EdaProcessLimits."
        )


def processor_time_refusal(tool: str, seconds: float) -> str:
    """Say that a tool was stopped at its processor-time ceiling.

    Parameters
    ----------
    tool : str
        Name of the tool that was stopped.
    seconds : float
        The ceiling it was started with.

    Returns
    -------
    str
        The limit, and what raises it.
    """
    return (
        f"{tool} used up the {_figure(seconds)} s of processor time it may take. "
        "In the Studio SC_NEUROCORE_STUDIO_EDA_PROCESS_CPU_SECONDS sets the limit; "
        "a Python caller sets cpu_seconds of EdaProcessLimits."
    )


def finished_children_processor_seconds() -> float:
    """Return the processor time of every child process this process has waited for."""
    spent = os.times()
    return spent.children_user + spent.children_system


def _figure(seconds: float) -> str:
    """Write a number of seconds without a needless fraction."""
    return str(round(seconds, 3)).removesuffix(".0")
