# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Starts of benchmark programs that measure five lanes or none

"""Start a benchmark program that refuses a host without all five lanes.

The program names the lanes that it misses and measures nothing. On such a host a test can check no more than that the
lanes are really absent.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Mapping

from tests.benchmark_program import BenchmarkHost, ProgramRun

_REFUSAL = re.compile(r"unavailable .+ backends: (.+)\n")
#: What juliapkg prints while it resolves its project, which it does for every repository that it has not seen before.
_RESOLVING = re.compile(r"(?m)^(?:\[juliapkg\]| {10}).*\n")


def measure_five_lanes(
    host: BenchmarkHost, *options: str, environment: Mapping[str, str] | None = None
) -> ProgramRun | None:
    """Start the program of a host, with every library that can be built here.

    Parameters
    ----------
    host : BenchmarkHost
        The host of the program.
    *options : str
        Options of the program.
    environment : Mapping[str, str] | None, default=None
        Variables set for the program only.

    Returns
    -------
    ProgramRun | None
        The run with the output of the program itself, or ``None`` where the program refused because of lanes that this
        host really lacks.
    """
    host.provide_what_compiles()
    run = host.run(*options, environment=environment)
    run = dataclasses.replace(run, output=_RESOLVING.sub("", run.output))
    if run.returncode != 2:
        return run
    refusal = _REFUSAL.fullmatch(run.output)
    assert refusal is not None, run.output + run.errors
    assert run.report is None
    host.expect_absent(refusal[1].split(", "), run.output)
    return None


__all__ = ["measure_five_lanes"]
