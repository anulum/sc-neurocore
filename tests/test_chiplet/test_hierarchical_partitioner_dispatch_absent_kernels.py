# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the hierarchical partitioner without its native kernels

"""Partition a graph on hosts on which a refinement kernel cannot run.

Each host is a real one: the package is laid out in a folder of the test, and its
interpreter lacks the engine and the Julia bridge. So the refusals are those that a user
of such a host reads.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from tests.studio_linked_installation import linked_installation, run_in_installation
from tests.studio_reduced_interpreter import reduced_interpreter
from tools.host_limits import time_limit

#: The module that looks for the kernels beside its own file.
RUNTIME = "chiplet/hierarchical_backend_runtime.py"
#: What a caller reads who asks for a kernel that this host does not have.
REFUSALS = {
    "rust": (
        "Rust KL refine requested but py_kl_refine not available; "
        "install sc_neurocore_engine wheel."
    ),
    "julia": (
        "Julia KL refine requested but juliacall and the maintained module "
        "are unavailable; install juliacall."
    ),
    "go": (
        "Go KL refine requested but libpartition.so is not built; run "
        "go build -buildmode=c-shared in accel/go/partition."
    ),
    "mojo": (
        "Mojo KL refine requested but libpartition.so is not built; run "
        "mojo build --emit shared-lib in accel/mojo/partition."
    ),
}
#: What a caller reads who hands a partition to one kernel before it was loaded.
UNLOADED = {
    "rust": (
        "Rust KL refine backend requested but py_kl_refine is not "
        "available; install sc_neurocore_engine wheel."
    ),
    "julia": "Julia KL refine backend not loaded; load the maintained module first.",
    "go": "Go KL refine shared library is not loaded",
    "mojo": "Mojo KL refine shared library is not loaded",
}

#: Ask for the kernel twice, for the automatic choice and for Python, then for the kernel alone.
_CHILD = """
import json, sys
from sc_neurocore.chiplet import CorrelationAwareGraph, CorrelationEdge, HierarchicalPartitioner

name = sys.argv[1]
graph = CorrelationAwareGraph(num_vertices=12, edges=[
    CorrelationEdge(u=v, v=(v + step) % 12, conn_weight=1.0, scc_weight=0.1 * step)
    for v in range(12) for step in (1, 5)])

def answer(call):
    try:
        return call()
    except RuntimeError as error:
        return str(error)

def partition(backend):
    owner = HierarchicalPartitioner(num_partitions=2, refine_backend=backend)
    return answer(lambda: owner.partition(graph)[0])

owner = HierarchicalPartitioner(num_partitions=2, refine_backend="python")
kernel = getattr(owner, "_refine_" + name)
print(json.dumps({
    "asked": [partition(name), partition(name)],
    "auto": partition("auto"),
    "python": partition("python"),
    "alone": answer(lambda: kernel([list(range(12))], graph.adjacency(), graph)),
}))
"""


@pytest.fixture(scope="module")
def interpreter(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Return an interpreter with neither the engine nor the Julia bridge."""
    return reduced_interpreter(
        tmp_path_factory.mktemp("interpreter"), withheld=["sc-neurocore-engine", "juliacall"]
    )


def _assert_absent(installed: Path, interpreter: Path, name: str) -> None:
    """Require both refusals of one kernel, and the numbers of Python from the automatic choice.

    Parameters
    ----------
    installed : Path
        The installation of the host.
    interpreter : Path
        Its interpreter.
    name : str
        The kernel that the host lacks.
    """
    report = run_in_installation(installed, _CHILD, name, interpreter=interpreter)
    assert report["asked"] == [REFUSALS[name]] * 2
    assert report["alone"] == UNLOADED[name]
    assert report["auto"] == report["python"]
    assert sorted(vertex for part in report["python"] for vertex in part) == list(range(12))


@pytest.mark.parametrize("name", ["rust", "julia"])
def test_the_partitioner_refuses_a_kernel_whose_package_is_missing(
    interpreter: Path, tmp_path: Path, name: str
) -> None:
    """The caller is told which package to install."""
    installed = linked_installation(tmp_path, real_files=[RUNTIME])
    _assert_absent(installed, interpreter, name)


@pytest.mark.parametrize("library", ["missing", "damaged", "another"])
@pytest.mark.parametrize("name", ["go", "mojo"])
def test_the_partitioner_refuses_a_library_that_cannot_refine(
    interpreter: Path, tmp_path: Path, name: str, library: str
) -> None:
    """A library that is not there, is no library, or has no such function is as good as none."""
    relative = f"accel/{name}/partition/libpartition.so"
    installed = linked_installation(tmp_path, real_files=[RUNTIME], withheld=[relative])
    path = installed / "sc_neurocore" / relative
    if library == "damaged":
        path.write_bytes(b"no shared object")
    elif library == "another":
        subprocess.run(
            ["cc", "-shared", "-fPIC", "-x", "c", "-o", str(path), "-"],
            input=b"int another_function(void) { return 1; }\n",
            check=True,
            timeout=time_limit(60),
        )
    _assert_absent(installed, interpreter, name)
