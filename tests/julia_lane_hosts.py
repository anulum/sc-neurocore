# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Hosts on which the Julia lane of a function cannot run

"""Call a function with a Julia backend on hosts on which that backend cannot run.

Each host is a real one: the package is laid out in a folder of the test, and its
interpreter lacks the withheld distributions. So the refusal, its reason and the
answers of the other backends are those that a user of such a host sees.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tests.julia_requirement import require_julia, require_julia_package
from tests.studio_linked_installation import linked_installation, run_in_installation
from tests.studio_reduced_interpreter import reduced_interpreter

#: The hosts on which Julia is not even started.
HOSTS_WITHOUT_JULIA = ("no-bridge", "no-such-julia", "julia-forbidden", "no-source")
#: The host whose Julia runs and does not take the source of the kernel.
HOST_WITH_A_BROKEN_SOURCE = "broken-source"


@dataclass(frozen=True)
class Lane:
    """One function with a Julia backend.

    Attributes
    ----------
    module : str
        Module of the function, below ``sc_neurocore``.
    loader : str
        Module that loads the backend, below ``sc_neurocore``.
    source : str
        Its Julia source, below ``accel/julia``.
    call : str
        The call, in terms of ``np``, ``rng``, ``module`` and ``backend``.
    refusal : str
        What the function says when its Julia backend cannot be used.
    libraries : tuple[str, ...]
        Native libraries of other backends, below ``accel``. They are left out, so that ``auto`` ends at Python.
    """

    module: str
    loader: str
    source: str
    call: str
    refusal: str
    libraries: tuple[str, ...] = ()


#: Call each backend with the same numbers, Julia twice: a refused one is as absent the second time.
_CHILD = """
import dataclasses, importlib, json, sys
import numpy as np

def plain(value):
    if dataclasses.is_dataclass(value):
        value = {each.name: getattr(value, each.name) for each in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {str(key): plain(each) for key, each in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(each) for each in value]
    return np.asarray(value).tolist() if isinstance(value, (np.ndarray, np.generic)) else value

module = importlib.import_module("sc_neurocore." + sys.argv[1])
report = {}
for backend in ("auto", "python", "julia", "julia"):
    rng = np.random.default_rng(7)
    try:
        report[backend] = plain(eval(sys.argv[2]))
    except RuntimeError as error:
        report[backend] = "RuntimeError: " + str(error)
print(json.dumps(report))
"""


def lane_interpreters(root: Path) -> dict[str, Path]:
    """Return an interpreter without the engine, and one that lacks the Julia bridge too.

    Parameters
    ----------
    root : Path
        An empty directory of the test.

    Returns
    -------
    dict[str, Path]
        The two interpreters under ``with-bridge`` and ``without-bridge``.
    """
    return {
        "with-bridge": reduced_interpreter(root / "a", withheld=["sc-neurocore-engine"]),
        "without-bridge": reduced_interpreter(
            root / "b", withheld=["sc-neurocore-engine", "juliacall"]
        ),
    }


def report_on_host(
    host: str, interpreters: Mapping[str, Path], root: Path, lane: Lane
) -> dict[str, Any]:
    """Call the function of a lane on one host.

    Parameters
    ----------
    host : str
        One of :data:`HOSTS_WITHOUT_JULIA`, or :data:`HOST_WITH_A_BROKEN_SOURCE`.
    interpreters : Mapping[str, Path]
        What :func:`lane_interpreters` returned.
    root : Path
        An empty directory of the test.
    lane : Lane
        The function.

    Returns
    -------
    dict[str, Any]
        For ``auto``, ``python`` and ``julia`` the answer, or the ``RuntimeError`` as text.
    """
    environment: dict[str, str] = {}
    if host == "no-such-julia":
        require_julia_package()
        environment = {
            "PYTHON_JULIACALL_EXE": str(root / "no-julia"),
            "PYTHON_JULIACALL_PROJECT": str(root),
            "PYTHON_JULIACALL_INIT": "yes",
        }
    elif host == "julia-forbidden":
        require_julia_package()
        environment = {"PYTHON_JULIACALL_INIT": "no"}
    elif host == HOST_WITH_A_BROKEN_SOURCE:
        require_julia()
    broken = host == HOST_WITH_A_BROKEN_SOURCE
    kernel = f"accel/julia/{lane.source}"
    # A changed source must be a copy: without it the path leads through a link into the checkout.
    installed = linked_installation(
        root / "host",
        real_files=[f"{lane.loader.replace('.', '/')}.py", *([kernel] if broken else [])],
        withheld=[
            *([kernel] if host == "no-source" else []),
            *(f"accel/{library}" for library in lane.libraries),
        ],
    )
    if broken:
        path = installed / "sc_neurocore" / kernel
        assert path.resolve().is_relative_to(root.resolve())
        path.write_text("module ((\n" + path.read_text(encoding="utf-8"), encoding="utf-8")
    without_bridge = host in ("no-bridge", "no-source")
    return run_in_installation(
        installed,
        _CHILD,
        lane.module,
        lane.call,
        environment=environment,
        interpreter=interpreters["without-bridge" if without_bridge else "with-bridge"],
    )


def assert_absent(report: Mapping[str, Any], lane: Lane) -> None:
    """Require the authored refusal from Julia, and the numbers of Python without it.

    Parameters
    ----------
    report : Mapping[str, Any]
        What :func:`report_on_host` returned.
    lane : Lane
        The function.
    """
    assert report["julia"] == f"RuntimeError: {lane.refusal}"
    assert report["auto"] == report["python"]
    assert not str(report["python"]).startswith("RuntimeError")


__all__ = [
    "HOSTS_WITHOUT_JULIA",
    "HOST_WITH_A_BROKEN_SOURCE",
    "Lane",
    "assert_absent",
    "lane_interpreters",
    "report_on_host",
]
