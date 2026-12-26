# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — a host without any accelerator, for tests of optional backends

"""Run a kernel with optional backends on a host that has none of them, then build one as its refusal says.

The package is laid out without the compiled libraries of one kernel, and the interpreter lacks the engine and
``juliacall``. Every refusal and every fallback is therefore the real one.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from tests.studio_linked_installation import linked_installation, run_in_installation
from tests.studio_reduced_interpreter import reduced_interpreter
from tools.host_limits import time_limit

#: The languages whose library is built beside its source, with the command that builds it.
COMPILED_LANES = ("go", "mojo")


@dataclass(frozen=True)
class BareHost:
    """An installation without accelerators and the interpreter that runs it.

    Attributes
    ----------
    kernel : str
        Name of the kernel, which is its folder below ``accel/go`` and ``accel/mojo``.
    source : Path
        The directory for ``PYTHONPATH``.
    interpreter : Path
        An interpreter without the engine and ``juliacall``.
    """

    kernel: str
    source: Path
    interpreter: Path

    def run(self, script: str, *arguments: str) -> dict[str, Any]:
        """Run ``script`` on this host and return its last JSON line.

        Parameters
        ----------
        script : str
            Python source whose last printed line is one JSON object.
        *arguments : str
            Its command-line arguments.

        Returns
        -------
        dict[str, Any]
            The decoded object.
        """
        return run_in_installation(self.source, script, *arguments, interpreter=self.interpreter)

    def expect_the_command(self, lane: str, refusal: str) -> None:
        """Check that a refusal states the library that is missing and the command that builds it.

        Parameters
        ----------
        lane : str
            ``"go"`` or ``"mojo"``.
        refusal : str
            The text of the :class:`ImportError`.
        """
        folder = self.source / "sc_neurocore/accel" / lane / self.kernel
        start = f"lib{self.kernel}.so is not built. Run: cd {folder} && {lane} build "
        assert refusal.startswith(start)

    def build(self, lane: str, refusal: str) -> None:
        """Build a library with the command that a refusal names, or skip without the compiler.

        Parameters
        ----------
        lane : str
            ``"go"`` or ``"mojo"``.
        refusal : str
            The text of the :class:`ImportError`.
        """
        if shutil.which(lane) is None:
            pytest.skip(f"the {lane} command is not installed")
        command = refusal.partition(" Run: ")[2]
        subprocess.run(
            command, shell=True, check=True, capture_output=True, timeout=time_limit(300)
        )


def bare_host(root: Path, kernel: str) -> BareHost:
    """Lay out a host without accelerators in ``root``.

    Parameters
    ----------
    root : Path
        An empty directory of the test.
    kernel : str
        Name of the kernel, for example ``"adc_to_spike"``.

    Returns
    -------
    BareHost
        The host.
    """
    folders = [f"accel/{lane}/{kernel}" for lane in COMPILED_LANES]
    source = linked_installation(
        root / "installed",
        real_files=[f"{folder}/__init__.py" for folder in folders],
        withheld=[f"{folder}/lib{kernel}.so" for folder in folders],
    )
    withheld = ["sc-neurocore-engine", "juliacall"]
    return BareHost(kernel, source, reduced_interpreter(root / "environment", withheld=withheld))


__all__ = ["COMPILED_LANES", "BareHost", "bare_host"]
