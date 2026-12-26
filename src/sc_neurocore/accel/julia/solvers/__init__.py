# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Continuous ODE Solvers using DiffEq.jl

"""Run the reference ``fusion_solver.jl`` ODE script through a Julia executable.

The run and its failure are reported through the module logger, not printed.
"""

from __future__ import annotations

import logging
import operator
import shutil
import subprocess
from pathlib import Path

_LOG = logging.getLogger(__name__)


class JuliaFusionSolver:
    """Run ``fusion_solver.jl`` (DifferentialEquations.jl) in a Julia subprocess.

    Parameters
    ----------
    julia_bin : str | None, default=None
        Julia executable to run; the ``julia`` found on ``PATH`` when omitted.

    Raises
    ------
    FileNotFoundError
        No executable was given and ``PATH`` holds no ``julia``.
    """

    def __init__(self, julia_bin: str | None = None) -> None:
        self.julia_script = Path(__file__).parent / "fusion_solver.jl"
        found = shutil.which("julia") if julia_bin is None else julia_bin
        if not found:
            raise FileNotFoundError("Julia binary not found on system PATH. Please install Julia.")
        self._julia_bin: str = found

    def run_dynamics(self, steps: int) -> None:
        """Time every case of the script over ``steps`` solves and wait for the end.

        The script prints the mean time of a solve of each case, after one solve that compiles it.

        Parameters
        ----------
        steps : int
            Number of timed solves of each case, at least 1; the only argument of the script.

        Raises
        ------
        ValueError
            If ``steps`` is smaller than 1.
        subprocess.CalledProcessError
            The Julia process exits with a non-zero status; the failure is
            logged before it is raised again.
        """
        solves = operator.index(steps)
        if solves < 1:
            raise ValueError(f"steps must be at least 1, got {solves}")
        _LOG.info("Running %s with %d solves per case", self.julia_script.name, solves)
        try:
            subprocess.run([self._julia_bin, str(self.julia_script), str(solves)], check=True)
        except subprocess.CalledProcessError as e:
            _LOG.error("Julia fusion solver failed: %s", e)
            raise
