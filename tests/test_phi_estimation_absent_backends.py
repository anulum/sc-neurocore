# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Phi estimation on hosts without its backends

"""Phi* refuses a backend that a host does not have, and uses NumPy instead when it may choose."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.analysis_backend_hosts import HOSTS, answers, bare_interpreter

_LIBRARIES = {
    "go": "accel/go/phi/libphi.so",
    "mojo": "accel/mojo/kernels/libphi.so",
}
_CASES = """
import numpy as np
from sc_neurocore.analysis.phi_estimation import phi_star

rng = np.random.default_rng(7)
shared = rng.normal(size=200)
data = np.vstack([shared + 0.3 * rng.normal(size=200) for _ in range(3)])
cases = {"phi": lambda backend: float(phi_star(data, tau=1, backend=backend))}
"""


@pytest.fixture(scope="module")
def interpreter(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Return an interpreter without the engine and the Julia bridge."""
    return bare_interpreter(tmp_path_factory.mktemp("bare") / "environment")


@pytest.mark.parametrize("host", HOSTS)
def test_phi_star_refuses_what_the_host_does_not_have(
    host: str, tmp_path: Path, interpreter: Path
) -> None:
    """A named backend is refused by its name; the automatic choice gives the NumPy value."""
    phi = answers(
        tmp_path,
        interpreter,
        host,
        module="analysis/phi_estimation.py",
        libraries=_LIBRARIES,
        cases=_CASES,
    )["phi"]
    value = phi.pop("python")
    assert isinstance(value, float)
    assert phi == {
        "auto": value,
        "rust": "Rust Phi backend is not available in this environment",
        "julia": "Julia Phi backend is not available",
        "go": "Go Phi backend is not available",
        "mojo": "Mojo Phi backend is not available",
    }
