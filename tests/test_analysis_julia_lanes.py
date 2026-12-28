# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The Julia lane of the analysis functions on hosts without a usable Julia

"""Ask the analysis functions for Julia on hosts on which it cannot run.

Each host is a real one: the package is laid out in a folder of the test, and its
interpreter lacks the withheld distributions. So the refusal, its reason and the
answers of the other backends are those that a user of such a host sees.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from tests.julia_requirement import require_julia, require_julia_package
from tests.studio_linked_installation import linked_installation, run_in_installation
from tests.studio_reduced_interpreter import reduced_interpreter


@dataclass(frozen=True)
class Lane:
    """One function with a Julia backend.

    Attributes
    ----------
    module : str
        Module of the function, below ``sc_neurocore``.
    source : str
        Its Julia source, below ``accel/julia``.
    call : str
        The call, in terms of ``np``, ``rng``, ``module`` and ``backend``.
    refusal : str
        What the function says when its Julia backend cannot be used.
    """

    module: str
    source: str
    call: str
    refusal: str


_TRAINS = "[rng.poisson(0.2, 200) for _ in range(4)]"
_CLOUDS = "rng.normal(size=(40, 3)), rng.normal(3.0, 1.0, size=(60, 3))"
_DIMENSIONALITY = "Julia dimensionality backend is not available"
LANES = {
    "phi": Lane(
        "analysis.phi_estimation",
        "analysis/phi_estimation.jl",
        "module.phi_star(rng.normal(size=(3, 80)), backend=backend)",
        "Julia Phi backend is not available",
    ),
    "pca": Lane(
        "analysis.spike_stats.dimensionality",
        "analysis/dimensionality.jl",
        f"module.spike_train_pca({_TRAINS}, n_components=2, backend=backend)",
        _DIMENSIONALITY,
    ),
    "demixed-pca": Lane(
        "analysis.spike_stats.dimensionality",
        "analysis/dimensionality.jl",
        f"module.demixed_pca({{0: {_TRAINS}, 1: {_TRAINS}}}, n_components=2, backend=backend)",
        _DIMENSIONALITY,
    ),
    "factor-analysis": Lane(
        "analysis.spike_stats.dimensionality",
        "analysis/dimensionality.jl",
        f"module.factor_analysis({_TRAINS}, n_factors=1, backend=backend)",
        _DIMENSIONALITY,
    ),
    "gpfa": Lane(
        "analysis.spike_stats.gpfa",
        "analysis/gpfa.jl",
        f"module.gpfa({_TRAINS}, n_latents=1, max_iter=2, backend=backend)",
        "Julia GPFA backend is not available",
    ),
    "isolation-distance": Lane(
        "analysis.spike_stats.sorting_quality",
        "analysis/sorting_quality.jl",
        f"module.isolation_distance({_CLOUDS}, backend=backend)",
        "Julia sorting-quality backend is not available",
    ),
    "l-ratio": Lane(
        "analysis.spike_stats.sorting_quality",
        "analysis/sorting_quality.jl",
        f"module.l_ratio({_CLOUDS}, backend=backend)",
        "Julia sorting-quality backend is not available",
    ),
    "curvature": Lane(
        "math.topology",
        "math/topology.jl",
        "module.ollivier_ricci_curvature(np.ones((4, 4)) - np.eye(4), 0, 1, backend=backend)",
        "Julia topology backend requested but juliacall + the "
        "accel/julia/math/topology.jl module is not available.",
    ),
}
#: Call each backend twice with the same numbers; a refused one is as absent the second time.
_CHILD = """
import importlib, json, sys
import numpy as np

def plain(value):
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


@pytest.fixture(scope="module")
def hosts(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Return an interpreter without the engine, and one that lacks the Julia bridge too."""
    root = tmp_path_factory.mktemp("interpreters")
    return {
        "with-bridge": reduced_interpreter(root / "a", withheld=["sc-neurocore-engine"]),
        "without-bridge": reduced_interpreter(
            root / "b", withheld=["sc-neurocore-engine", "juliacall"]
        ),
    }


def _report(
    interpreter: Path,
    root: Path,
    lane: Lane,
    *,
    source: str | None = "",
    environment: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Call the function of a lane in an installation of its own.

    ``source`` is added to the start of the Julia source; ``None`` leaves the file out.
    """
    kernel = f"accel/julia/{lane.source}"
    # A changed source must be a copy: without it the path leads through a link into the checkout.
    installed = linked_installation(
        root,
        real_files=[f"{lane.module.replace('.', '/')}.py", *([kernel] if source else [])],
        withheld=[kernel] if source is None else [],
    )
    if source:
        path = installed / "sc_neurocore" / kernel
        assert path.resolve().is_relative_to(root.resolve())
        path.write_text(source + path.read_text(encoding="utf-8"), encoding="utf-8")
    return run_in_installation(
        installed,
        _CHILD,
        lane.module,
        lane.call,
        environment=environment,
        interpreter=interpreter,
    )


def _assert_absent(report: Mapping[str, Any], lane: Lane) -> None:
    """Require the authored refusal from Julia, and the numbers of Python without it."""
    assert report["julia"] == f"RuntimeError: {lane.refusal}"
    assert report["auto"] == report["python"]
    assert not str(report["python"]).startswith("RuntimeError")


@pytest.mark.parametrize("name", LANES)
def test_a_host_without_the_bridge_has_no_julia_lane(
    hosts: dict[str, Path], tmp_path: Path, name: str
) -> None:
    """The package ``juliacall`` is an extra that most hosts do not have."""
    _assert_absent(_report(hosts["without-bridge"], tmp_path, LANES[name]), LANES[name])


@pytest.mark.parametrize("name", LANES)
def test_a_julia_that_does_not_start_is_an_absent_lane(
    hosts: dict[str, Path], tmp_path: Path, name: str
) -> None:
    """The bridge is installed and names a Julia that is missing: its own error stays inside."""
    require_julia_package()
    broken = {
        "PYTHON_JULIACALL_EXE": str(tmp_path / "no-julia"),
        "PYTHON_JULIACALL_PROJECT": str(tmp_path),
        "PYTHON_JULIACALL_INIT": "yes",
    }
    report = _report(hosts["with-bridge"], tmp_path / "host", LANES[name], environment=broken)
    _assert_absent(report, LANES[name])


@pytest.mark.parametrize("name", LANES)
def test_a_julia_that_must_not_start_is_an_absent_lane(
    hosts: dict[str, Path], tmp_path: Path, name: str
) -> None:
    """``PYTHON_JULIACALL_INIT=no`` leaves a bridge without a running Julia."""
    require_julia_package()
    report = _report(
        hosts["with-bridge"], tmp_path, LANES[name], environment={"PYTHON_JULIACALL_INIT": "no"}
    )
    _assert_absent(report, LANES[name])


@pytest.mark.parametrize("name", LANES)
def test_an_installation_without_the_julia_source_has_no_julia_lane(
    hosts: dict[str, Path], tmp_path: Path, name: str
) -> None:
    """The source is looked for before Julia is started."""
    report = _report(hosts["without-bridge"], tmp_path, LANES[name], source=None)
    _assert_absent(report, LANES[name])


@pytest.mark.parametrize("name", ["phi", "pca", "gpfa", "isolation-distance", "curvature"])
def test_a_source_that_julia_does_not_take_is_an_absent_lane(
    hosts: dict[str, Path], tmp_path: Path, name: str
) -> None:
    """Julia runs and refuses the source of the module."""
    require_julia()
    report = _report(hosts["with-bridge"], tmp_path, LANES[name], source="module ((\n")
    _assert_absent(report, LANES[name])
