# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Curvature of a graph on hosts that lack its kernels

"""Curvature of a graph on hosts that have none, one or an unusable one of the kernels.

A host is a folder with the package and an interpreter without the engine and the Julia
bridge. Each test puts there what its host has, so nothing in the running process is replaced.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest

from tests.engine_requirement import require_engine
from tests.studio_linked_installation import (
    SOURCE_PACKAGE,
    linked_installation,
    run_in_installation,
)
from tests.studio_reduced_interpreter import reduced_interpreter
from tools.host_limits import time_limit

#: The module that looks for the kernels beside its own file.
MODULE = "math/topology.py"
#: Where the package keeps the shared library of a kernel.
LIBRARIES = {
    "go": "accel/go/topology/libtopology.so",
    "mojo": "accel/mojo/math/libtopology.so",
}
#: The Julia source of the curvature.
JULIA_SOURCE = "accel/julia/math/topology.jl"
#: What a caller reads who asks for a kernel that this host does not have.
REFUSALS = {
    "rust": (
        "Rust topology backend requested but py_ollivier_ricci_curvature "
        "is not available; install the sc_neurocore_engine wheel."
    ),
    "julia": (
        "Julia topology backend requested but juliacall + the "
        "accel/julia/math/topology.jl module is not available."
    ),
    "go": (
        "Go topology backend requested but libtopology.so is not built; "
        "run `cd src/sc_neurocore/accel/go/topology && "
        "go build -buildmode=c-shared -o libtopology.so topology.go`."
    ),
    "mojo": (
        "Mojo topology backend requested but libtopology.so is not built; "
        "run `cd src/sc_neurocore/accel/mojo/math && "
        "mojo build --emit shared-lib -o libtopology.so topology.mojo`."
    ),
}
#: What the way to one kernel says when nothing was loaded before.
UNLOADED = {
    "rust": "Rust topology backend probed False; cannot dispatch",
    "julia": "Julia topology module not loaded; cannot dispatch",
    "go": "Go topology library not loaded; cannot dispatch",
    "mojo": "Mojo topology library not loaded; cannot dispatch",
}
#: The curvature of an edge between five nodes that are all coupled alike: the walks from its
#: ends share all but 3/8 of their weight, and that has one edge to go.
COMPLETE = 0.625
#: A shared library of something else.
ANOTHER = "int another_function(void) { return 1; }\n"

#: Ask one kernel before it was looked for, then twice by name, then the automatic choice, then
#: Python.
_CHILD = """
import json, sys
import numpy as np
from sc_neurocore.math import topology

name = sys.argv[1]
graph = np.ones((5, 5)) - np.eye(5)

def answer(call):
    try:
        return call()
    except RuntimeError as error:
        return str(error)

def curvature(backend):
    return answer(lambda: topology.ollivier_ricci_curvature(graph, 0, 1, backend=backend))

print(json.dumps({
    "alone": answer(lambda: getattr(topology, f"_ollivier_ricci_{name}")(graph, 0, 1)),
    "asked": [curvature(name), curvature(name)],
    "auto": curvature("auto"),
    "python": curvature("python"),
}))
"""


@pytest.fixture(scope="module")
def interpreter(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Return an interpreter with neither the engine nor the Julia bridge."""
    root = tmp_path_factory.mktemp("interpreter") / "bare"
    return reduced_interpreter(root, withheld=["sc-neurocore-engine", "juliacall"])


def _host(root: Path, *, without: tuple[str, ...] = ()) -> Path:
    """Lay out the package without the libraries of Go and Mojo.

    Parameters
    ----------
    root : Path
        An empty directory of the test.
    without : tuple[str, ...], default=()
        Further files of the package that this host does not have.

    Returns
    -------
    Path
        The directory for the ``PYTHONPATH`` of a child.
    """
    withheld = [*LIBRARIES.values(), *without]
    return linked_installation(root, real_files=[MODULE], withheld=withheld)


def _report(installed: Path, interpreter: Path | None, name: str) -> dict[str, Any]:
    """Ask a host for the curvature of an edge between five nodes.

    Parameters
    ----------
    installed : Path
        What :func:`_host` returned.
    interpreter : Path | None
        The interpreter of the host. None is the running one.
    name : str
        The kernel that is asked for.

    Returns
    -------
    dict[str, Any]
        ``alone``, ``asked`` twice, ``auto`` and ``python``: the curvature, or the
        ``RuntimeError`` as text.
    """
    return run_in_installation(installed, _CHILD, name, interpreter=interpreter)


def _assert_absent(installed: Path, interpreter: Path | None, name: str) -> None:
    """Require the refusal of one kernel, and Python from the automatic choice.

    Parameters
    ----------
    installed : Path
        The installation of the host.
    interpreter : Path | None
        Its interpreter. None is the running one.
    name : str
        The kernel that the host lacks.
    """
    seen = _report(installed, interpreter, name)
    assert seen["alone"] == UNLOADED[name]
    assert seen["asked"] == [REFUSALS[name]] * 2
    assert seen["auto"] == seen["python"] == pytest.approx(COMPLETE, abs=1e-12)


@pytest.mark.parametrize("name", sorted(REFUSALS))
def test_a_host_without_kernels_names_what_is_missing(
    interpreter: Path, tmp_path: Path, name: str
) -> None:
    """The caller reads what to install or to build, and the automatic choice ends at Python."""
    _assert_absent(_host(tmp_path), interpreter, name)


@pytest.mark.parametrize("name", sorted(LIBRARIES))
def test_a_library_without_the_curvature_is_as_good_as_none(
    interpreter: Path, tmp_path: Path, name: str
) -> None:
    """A shared library that has no such function is not taken for the kernel."""
    installed = _host(tmp_path)
    subprocess.run(
        ["cc", "-shared", "-fPIC", "-x", "c", "-o"]
        + [str(installed / "sc_neurocore" / LIBRARIES[name]), "-"],
        input=ANOTHER.encode(),
        check=True,
        timeout=time_limit(60),
    )
    _assert_absent(installed, interpreter, name)


@pytest.mark.parametrize("name", sorted(LIBRARIES))
def test_a_file_that_is_no_library_is_as_good_as_none(
    interpreter: Path, tmp_path: Path, name: str
) -> None:
    """A damaged file is not taken for the kernel."""
    installed = _host(tmp_path)
    (installed / "sc_neurocore" / LIBRARIES[name]).write_bytes(b"no shared object")
    _assert_absent(installed, interpreter, name)


@pytest.mark.parametrize("name", sorted(LIBRARIES))
def test_a_host_with_the_library_uses_it(interpreter: Path, tmp_path: Path, name: str) -> None:
    """The library beside its source answers, and the automatic choice still takes Python."""
    built = SOURCE_PACKAGE / LIBRARIES[name]
    if not built.is_file():
        pytest.skip(f"{name}: {LIBRARIES[name]} not built")
    installed = _host(tmp_path)
    (installed / "sc_neurocore" / LIBRARIES[name]).symlink_to(built)
    seen = _report(installed, interpreter, name)
    assert seen["alone"] == UNLOADED[name]
    assert seen["asked"] == [pytest.approx(COMPLETE, abs=1e-9)] * 2
    assert seen["auto"] == seen["python"]


def test_a_package_without_the_julia_source_has_no_julia(tmp_path: Path) -> None:
    """An installation that left the source out refuses like one without the bridge."""
    _assert_absent(_host(tmp_path, without=(JULIA_SOURCE,)), None, "julia")


def test_an_engine_without_the_curvature_is_as_good_as_none(
    interpreter: Path, tmp_path: Path
) -> None:
    """An engine that is older than the curvature is not taken for the kernel."""
    installed = _host(tmp_path)
    (installed / "sc_neurocore_engine.py").write_text("", encoding="utf-8")
    _assert_absent(installed, interpreter, "rust")


def test_a_host_with_the_engine_takes_it_by_itself(interpreter: Path, tmp_path: Path) -> None:
    """Where the engine is installed the automatic choice is Rust."""
    extension = require_engine().__file__
    assert extension is not None
    installed = _host(tmp_path)
    (installed / "sc_neurocore_engine").symlink_to(Path(extension).parent)
    seen = _report(installed, interpreter, "rust")
    assert seen["alone"] == seen["asked"][0] == seen["asked"][1] == seen["auto"]
    assert seen["auto"] == pytest.approx(seen["python"], abs=1e-9)
