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

A kernel lies in ``accel/<lane>/<kernel>`` beside the wrapper that opens its library. A dispatcher
that opens its libraries itself has them in other folders, which the caller names.
"""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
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
        Name of the kernel.
    source : Path
        The directory for ``PYTHONPATH``.
    interpreter : Path
        An interpreter without the withheld distributions.
    folders : Mapping[str, str], default=field(default_factory=dict)
        Folder of the kernel below ``accel`` for each lane in which it is not ``<lane>/<kernel>``.
    """

    kernel: str
    source: Path
    interpreter: Path
    folders: Mapping[str, str] = field(default_factory=dict)

    def folder(self, lane: str) -> Path:
        """Return the folder with the source and the library of a lane.

        Parameters
        ----------
        lane : str
            ``"go"``, ``"mojo"`` or ``"julia"``.

        Returns
        -------
        Path
            The folder in this installation.
        """
        below = self.folders.get(lane, f"{lane}/{self.kernel}")
        return self.source / "sc_neurocore/accel" / below

    def run(
        self, script: str, *arguments: str, environment: Mapping[str, str] | None = None
    ) -> dict[str, Any]:
        """Run ``script`` on this host and return its last JSON line.

        Parameters
        ----------
        script : str
            Python source whose last printed line is one JSON object.
        *arguments : str
            Its command-line arguments.
        environment : Mapping[str, str] | None, default=None
            Variables set for the child only.

        Returns
        -------
        dict[str, Any]
            The decoded object.
        """
        return run_in_installation(
            self.source,
            script,
            *arguments,
            environment=environment,
            interpreter=self.interpreter,
        )

    def expect_the_command(self, lane: str, refusal: str) -> None:
        """Check that a refusal states the library that is missing and the command that builds it.

        Parameters
        ----------
        lane : str
            ``"go"`` or ``"mojo"``.
        refusal : str
            The text of the :class:`ImportError`.
        """
        folder = self.folder(lane)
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


def bare_host(
    root: Path,
    kernel: str,
    *,
    folders: Mapping[str, str] | None = None,
    withheld: Sequence[str] = ("sc-neurocore-engine", "juliacall"),
) -> BareHost:
    """Lay out a host without accelerators in ``root``.

    Parameters
    ----------
    root : Path
        An empty directory of the test.
    kernel : str
        Name of the kernel, for example ``"adc_to_spike"``.
    folders : Mapping[str, str] | None, default=None
        Folder below ``accel`` for each of the lanes ``go``, ``mojo`` and ``julia`` when
        ``accel/<kernel>.py`` opens the kernels itself. That file and these folders are then real
        ones. Without it each compiled lane has its wrapper in ``accel/<lane>/<kernel>``.
    withheld : Sequence[str], default=("sc-neurocore-engine", "juliacall")
        Distributions that the interpreter does not have.

    Returns
    -------
    BareHost
        The host.
    """
    if folders is None:
        places = [f"accel/{lane}/{kernel}" for lane in COMPILED_LANES]
        real_files = [f"{place}/__init__.py" for place in places]
        absent = [f"{place}/lib{kernel}.so" for place in places]
    else:
        real_files = [f"accel/{kernel}.py", f"accel/{folders['julia']}/__init__.py"]
        absent = [f"accel/{folders[lane]}/lib{kernel}.so" for lane in COMPILED_LANES]
        # The build writes a header beside its library: not through a link to the committed one.
        absent.append(f"accel/{folders['go']}/lib{kernel}.h")
    source = linked_installation(root / "installed", real_files=real_files, withheld=absent)
    interpreter = reduced_interpreter(root / "environment", withheld=withheld)
    return BareHost(kernel, source, interpreter, folders or {})


__all__ = ["COMPILED_LANES", "BareHost", "bare_host"]
