# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Sorting quality on hosts without its backends

"""Isolation distance and L-ratio refuse a backend that a host does not have, and use NumPy by themselves."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.analysis_backend_hosts import HOSTS, answers, bare_interpreter

_LIBRARIES = {
    "go": "accel/go/sorting_quality/libsorting_quality.so",
    "mojo": "accel/mojo/kernels/libsorting_quality.so",
}
_CASES = """
import numpy as np
from sc_neurocore.analysis.spike_stats.sorting_quality import isolation_distance, l_ratio

rng = np.random.default_rng(7)
cluster, noise = rng.normal(0.0, 1.0, (10, 2)), rng.normal(3.0, 1.5, (20, 2))
cases = {
    "isolation": lambda backend: float(isolation_distance(cluster, noise, backend=backend)),
    "ratio": lambda backend: float(l_ratio(cluster, noise, backend=backend)),
}
"""


@pytest.fixture(scope="module")
def interpreter(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Return an interpreter without the engine and the Julia bridge."""
    return bare_interpreter(tmp_path_factory.mktemp("bare") / "environment")


@pytest.mark.parametrize("host", HOSTS)
def test_the_metrics_refuse_what_the_host_does_not_have(
    host: str, tmp_path: Path, interpreter: Path
) -> None:
    """A named backend is refused by its name; the automatic choice gives the NumPy value."""
    metrics = answers(
        tmp_path,
        interpreter,
        host,
        module="analysis/spike_stats/sorting_quality.py",
        libraries=_LIBRARIES,
        cases=_CASES,
    )
    assert list(metrics) == ["isolation", "ratio"]
    for answer in metrics.values():
        value = answer.pop("python")
        assert value > 0.0
        assert answer == {
            "auto": value,
            "rust": "Rust sorting-quality backend is not available in this environment",
            "julia": "Julia sorting-quality backend is not available",
            "go": "Go sorting-quality backend is not available",
            "mojo": "Mojo sorting-quality backend is not available",
        }
