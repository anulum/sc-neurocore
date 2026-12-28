# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — hosts on which the Kalman filter runs

"""Lay out hosts for the Kalman filter and ask it there for each backend.

A host is a folder with the package and an interpreter without the engine and the Julia
bridge. What it has of the kernels is what a test puts there, so nothing in the running
process is replaced.
"""

from __future__ import annotations

import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from sc_neurocore.accel.host_isa import at_least, host_level
from sc_neurocore.accel.mojo.isa_baseline import MOJO_TARGET_CPU
from tests.engine_requirement import require_engine
from tests.julia_requirement import require_julia
from tests.studio_linked_installation import SOURCE_PACKAGE, linked_installation
from tests.studio_linked_installation import run_in_installation
from tests.studio_reduced_interpreter import reduced_interpreter
from tools.host_limits import time_limit

#: The module that looks for the kernels beside its own file.
LOADER = "world_model/_lgssm_backends.py"
#: Where the package keeps the shared library of a kernel.
LIBRARIES = {
    "go": "accel/go/lgssm/liblgssm.so",
    "mojo": "accel/mojo/world_model/liblgssm.so",
}
#: The Julia source of the filter.
JULIA_SOURCE = "accel/julia/world_model/predictive_model.jl"

#: Ask for one kernel alone before it was looked for, then twice through the filter, then for
#: the automatic choice and for Python.
_CHILD = """
import importlib, json, sys
import numpy as np
from sc_neurocore.world_model import predictive_model as module
from sc_neurocore.world_model._lgssm_backends import filter_native, resolve_backend

name = sys.argv[1]
engine = [module._HAS_RUST_LGSSM]
if len(sys.argv) > 2:
    sys.path.insert(0, sys.argv[2])
    importlib.invalidate_caches()
model = module.LinearGaussianSSM(
    A=0.9 * np.eye(2), B=np.zeros((2, 0)), C=np.eye(2), D=np.zeros((2, 0)),
    Q=0.1 * np.eye(2), R=0.2 * np.eye(2), mu_0=np.zeros(2), Sigma_0=np.eye(2))
observations = np.random.default_rng(7).normal(size=(5, 2))

def answer(call):
    try:
        result = call()
    except RuntimeError as error:
        return str(error)
    return [result.means.tolist(), result.covariances.tolist(), result.log_likelihood]

def filtered(backend):
    return answer(lambda: module.KalmanFilter(model).filter(observations, backend=backend))

report = {
    "placeholder": answer(module._missing_rust_kalman_filter),
    "alone": answer(lambda: filter_native(name, model, observations, np.zeros((5, 0)))),
    "asked": [filtered(name), filtered(name)],
    "choice": resolve_backend("auto"),
    "auto": filtered("auto"),
    "python": filtered("python"),
}
print(json.dumps({**report, "engine": [*engine, module._HAS_RUST_LGSSM]}))
"""


def require_kernel(name: str) -> None:
    """Skip a test whose kernel is not on this host.

    Parameters
    ----------
    name : str
        ``python``, ``rust``, ``julia``, ``go`` or ``mojo``.
    """
    if name == "rust":
        require_engine()
    elif name == "julia":
        require_julia()
    elif name in LIBRARIES and not (SOURCE_PACKAGE / LIBRARIES[name]).is_file():
        pytest.skip(f"{name}: {LIBRARIES[name]} not built")
    require_processor(name)


def require_processor(name: str) -> None:
    """Skip a test whose library the package does not open on this processor.

    Libraries of Mojo are built for one instruction set. On a processor below it the package
    refuses every one of them, also one that a test compiled itself.

    Parameters
    ----------
    name : str
        ``python``, ``rust``, ``julia``, ``go`` or ``mojo``.
    """
    if name == "mojo" and not at_least(level := host_level(), MOJO_TARGET_CPU):
        pytest.skip(f"mojo: libraries need {MOJO_TARGET_CPU}, this processor has {level}")


def bare_interpreter(root: Path) -> Path:
    """Return an interpreter with neither the engine nor the Julia bridge.

    Parameters
    ----------
    root : Path
        An absent directory for its environment.

    Returns
    -------
    Path
        The interpreter.
    """
    return reduced_interpreter(root, withheld=["sc-neurocore-engine", "juliacall"])


def host(
    root: Path,
    *,
    libraries: Mapping[str, str | None] | None = None,
    julia_source: str | None = None,
) -> Path:
    """Lay out the package without the libraries of Go and Mojo, except those that are given.

    Parameters
    ----------
    root : Path
        An empty directory of the test.
    libraries : Mapping[str, str | None] | None, default=None
        For ``go`` or ``mojo`` the C source of the library that the host has instead, or None
        for the library that the build made.
    julia_source : str | None, default=None
        The text of the Julia source that the host has instead of the one of the package.

    Returns
    -------
    Path
        The directory for the ``PYTHONPATH`` of a child.
    """
    withheld = [*LIBRARIES.values(), *([] if julia_source is None else [JULIA_SOURCE])]
    installed = linked_installation(root, real_files=[LOADER], withheld=withheld)
    if julia_source is not None:
        (installed / "sc_neurocore" / JULIA_SOURCE).write_text(julia_source, encoding="utf-8")
    for name, source in (libraries or {}).items():
        path = installed / "sc_neurocore" / LIBRARIES[name]
        if source is None:
            path.symlink_to(SOURCE_PACKAGE / LIBRARIES[name])
        else:
            subprocess.run(
                ["cc", "-shared", "-fPIC", "-x", "c", "-o", str(path), "-"],
                input=source.encode(),
                check=True,
                timeout=time_limit(60),
            )
    return installed


def give_engine(installed: Path, getter: str | None) -> None:
    """Put the compiled engine on a host, with another module of world models.

    Parameters
    ----------
    installed : Path
        What :func:`host` returned, or another directory for the module path.
    getter : str | None
        The text of that module. None leaves it out, as in an engine that is older than it.
    """
    extension = require_engine().__file__
    assert extension is not None
    package = installed / "sc_neurocore_engine"
    package.mkdir()
    for entry in Path(extension).parent.iterdir():
        if entry.name not in ("__pycache__", "world_model.py"):
            (package / entry.name).symlink_to(entry)
    if getter is not None:
        (package / "world_model.py").write_text(getter, encoding="utf-8")


def report(
    installed: Path,
    interpreter: Path | None,
    name: str,
    *,
    later: Path | None = None,
) -> dict[str, Any]:
    """Filter five observations on a host.

    Parameters
    ----------
    installed : Path
        What :func:`host` returned.
    interpreter : Path | None
        The interpreter of the host. None is the running one.
    name : str
        The kernel that is asked for.
    later : Path | None, default=None
        A directory for the module path once the filter was imported, with packages that
        reach the host only then.

    Returns
    -------
    dict[str, Any]
        ``alone``, ``asked`` twice, ``auto`` and ``python``: the moments and the likelihood, or
        the ``RuntimeError`` as text; ``choice``: what ``auto`` stands for; ``engine``: whether
        the facade says that the engine has the filter, at the start and at the end;
        ``placeholder``: what stands in for it.
    """
    arguments = [name] if later is None else [name, str(later)]
    return run_in_installation(installed, _CHILD, *arguments, interpreter=interpreter)


__all__ = [
    "JULIA_SOURCE",
    "LIBRARIES",
    "bare_interpreter",
    "give_engine",
    "host",
    "report",
    "require_kernel",
    "require_processor",
]
