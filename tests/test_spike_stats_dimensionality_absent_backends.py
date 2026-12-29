# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Dimensionality reduction on hosts without its backends

"""The three reductions refuse a backend that a host does not have, and use NumPy by themselves."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.analysis_backend_hosts import HOSTS, answers, bare_interpreter

_LIBRARIES = {
    "go": "accel/go/dimensionality/libdimensionality.so",
    "mojo": "accel/mojo/kernels/libdimensionality.so",
}
_CASES = """
import numpy as np
from sc_neurocore.analysis.spike_stats.dimensionality import (
    demixed_pca, factor_analysis, spike_train_pca,
)

rng = np.random.default_rng(3)
trains = [(rng.random(400) < 0.1 + 0.04 * i).astype(np.int8) for i in range(6)]
conditions = {0: trains[:3], 1: trains[3:]}
lists = lambda result: [part.tolist() for part in result]
cases = {
    "pca": lambda backend: lists(spike_train_pca(trains, 3, 10, backend=backend)),
    "demixed": lambda backend: lists(demixed_pca(conditions, 2, 10, backend=backend)),
    "factors": lambda backend: lists(factor_analysis(trains, 2, 10, 30, backend=backend)),
}
"""


@pytest.fixture(scope="module")
def interpreter(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Return an interpreter without the engine and the Julia bridge."""
    return bare_interpreter(tmp_path_factory.mktemp("bare") / "environment")


@pytest.mark.parametrize("host", HOSTS)
def test_the_reductions_refuse_what_the_host_does_not_have(
    host: str, tmp_path: Path, interpreter: Path
) -> None:
    """A named backend is refused by its name; the automatic choice gives the NumPy result."""
    reductions = answers(
        tmp_path,
        interpreter,
        host,
        module="analysis/spike_stats/dimensionality.py",
        libraries=_LIBRARIES,
        cases=_CASES,
    )
    sizes = {name: [len(part) for part in answer["python"]] for name, answer in reductions.items()}
    assert sizes == {"pca": [3, 3], "demixed": [2, 2], "factors": [6, 6]}
    for answer in reductions.values():
        assert answer == {
            "python": answer["python"],
            "auto": answer["python"],
            "rust": "Rust dimensionality backend is not available in this environment",
            "julia": "Julia dimensionality backend is not available",
            "go": "Go dimensionality backend is not available",
            "mojo": "Mojo dimensionality backend is not available",
        }
