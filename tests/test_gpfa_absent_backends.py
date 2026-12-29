# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — GPFA on hosts without its backends

"""GPFA refuses a backend that a host does not have, and fits with NumPy instead when it may choose."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.analysis_backend_hosts import HOSTS, answers, bare_interpreter

_LIBRARIES = {
    "go": "accel/go/gpfa/libgpfa.so",
    "mojo": "accel/mojo/kernels/libgpfa.so",
}
_CASES = """
import numpy as np
from sc_neurocore.analysis.spike_stats.gpfa import gpfa

rng = np.random.default_rng(0)
trains = [(rng.random(120) < 0.1 + 0.1 * i).astype(np.int32) for i in range(3)]


def fit(backend):
    result = gpfa(trains, n_latents=2, bin_ms=20.0, max_iter=3, backend=backend)
    return [result["trajectories"].tolist(), result["log_likelihoods"]]


cases = {"fit": fit}
"""


@pytest.fixture(scope="module")
def interpreter(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Return an interpreter without the engine and the Julia bridge."""
    return bare_interpreter(tmp_path_factory.mktemp("bare") / "environment")


@pytest.mark.parametrize("host", HOSTS)
def test_gpfa_refuses_what_the_host_does_not_have(
    host: str, tmp_path: Path, interpreter: Path
) -> None:
    """A named backend is refused by its name; the automatic choice gives the NumPy fit."""
    fit = answers(
        tmp_path,
        interpreter,
        host,
        module="analysis/spike_stats/gpfa.py",
        libraries=_LIBRARIES,
        cases=_CASES,
    )["fit"]
    trajectories, likelihoods = fit.pop("python")
    assert [len(latent) for latent in trajectories] == [6, 6]
    assert len(likelihoods) == 3
    assert fit == {
        "auto": [trajectories, likelihoods],
        "rust": "Rust GPFA backend is not available in this environment",
        "julia": "Julia GPFA backend is not available",
        "go": "Go GPFA backend is not available",
        "mojo": "Mojo GPFA backend is not available",
    }
