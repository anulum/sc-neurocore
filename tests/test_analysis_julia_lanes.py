# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The Julia lane of the analysis functions on hosts without a usable Julia

"""Ask the analysis functions for Julia on hosts on which it cannot run."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.julia_lane_hosts import (
    HOST_WITH_A_BROKEN_SOURCE,
    HOSTS_WITHOUT_JULIA,
    Lane,
    assert_absent,
    lane_interpreters,
    report_on_host,
)

_TRAINS = "[rng.poisson(0.2, 200) for _ in range(4)]"
_CLOUDS = "rng.normal(size=(40, 3)), rng.normal(3.0, 1.0, size=(60, 3))"
_DIMENSIONALITY = "Julia dimensionality backend is not available"
LANES = {
    "phi": Lane(
        "analysis.phi_estimation",
        "analysis.phi_estimation",
        "analysis/phi_estimation.jl",
        "module.phi_star(rng.normal(size=(3, 80)), backend=backend)",
        "Julia Phi backend is not available",
    ),
    "pca": Lane(
        "analysis.spike_stats.dimensionality",
        "analysis.spike_stats.dimensionality",
        "analysis/dimensionality.jl",
        f"module.spike_train_pca({_TRAINS}, n_components=2, backend=backend)",
        _DIMENSIONALITY,
    ),
    "demixed-pca": Lane(
        "analysis.spike_stats.dimensionality",
        "analysis.spike_stats.dimensionality",
        "analysis/dimensionality.jl",
        f"module.demixed_pca({{0: {_TRAINS}, 1: {_TRAINS}}}, n_components=2, backend=backend)",
        _DIMENSIONALITY,
    ),
    "factor-analysis": Lane(
        "analysis.spike_stats.dimensionality",
        "analysis.spike_stats.dimensionality",
        "analysis/dimensionality.jl",
        f"module.factor_analysis({_TRAINS}, n_factors=1, backend=backend)",
        _DIMENSIONALITY,
    ),
    "gpfa": Lane(
        "analysis.spike_stats.gpfa",
        "analysis.spike_stats.gpfa",
        "analysis/gpfa.jl",
        f"module.gpfa({_TRAINS}, n_latents=1, max_iter=2, backend=backend)",
        "Julia GPFA backend is not available",
    ),
    "isolation-distance": Lane(
        "analysis.spike_stats.sorting_quality",
        "analysis.spike_stats.sorting_quality",
        "analysis/sorting_quality.jl",
        f"module.isolation_distance({_CLOUDS}, backend=backend)",
        "Julia sorting-quality backend is not available",
    ),
    "l-ratio": Lane(
        "analysis.spike_stats.sorting_quality",
        "analysis.spike_stats.sorting_quality",
        "analysis/sorting_quality.jl",
        f"module.l_ratio({_CLOUDS}, backend=backend)",
        "Julia sorting-quality backend is not available",
    ),
    "curvature": Lane(
        "math.topology",
        "math.topology",
        "math/topology.jl",
        "module.ollivier_ricci_curvature(np.ones((4, 4)) - np.eye(4), 0, 1, backend=backend)",
        "Julia topology backend requested but juliacall + the "
        "accel/julia/math/topology.jl module is not available.",
    ),
}


@pytest.fixture(scope="module")
def interpreters(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Return the interpreters of the hosts."""
    return lane_interpreters(tmp_path_factory.mktemp("interpreters"))


@pytest.mark.parametrize("host", HOSTS_WITHOUT_JULIA)
@pytest.mark.parametrize("name", LANES)
def test_a_host_on_which_julia_does_not_start_has_no_julia_lane(
    interpreters: dict[str, Path], tmp_path: Path, name: str, host: str
) -> None:
    """The error of the bridge stays inside, and the source is looked for before Julia is started."""
    assert_absent(report_on_host(host, interpreters, tmp_path, LANES[name]), LANES[name])


@pytest.mark.parametrize("name", ["phi", "pca", "gpfa", "isolation-distance", "curvature"])
def test_a_source_that_julia_does_not_take_is_an_absent_lane(
    interpreters: dict[str, Path], tmp_path: Path, name: str
) -> None:
    """Julia runs and refuses the source of the module."""
    report = report_on_host(HOST_WITH_A_BROKEN_SOURCE, interpreters, tmp_path, LANES[name])
    assert_absent(report, LANES[name])
