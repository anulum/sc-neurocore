# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for MPI driver contracts

"""The MPI driver in one process, with or without ``mpi4py``.

``tests/test_mpi_driver_real.py`` runs it on several ranks.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sc_neurocore.accel.mpi_driver import MPIDriver


@pytest.mark.parametrize("array", [np.array([42.0]), np.arange(6, dtype=np.int8).reshape(2, 3)])
def test_one_process_keeps_the_array_itself(array: np.ndarray[Any, Any]) -> None:
    """Nothing is copied where nothing has to travel."""
    driver = MPIDriver()
    assert (driver.rank, driver.size) == (0, 1)
    assert driver.scatter_workload(array) is array
    assert driver.gather_results(array) is array


@pytest.mark.parametrize(
    ("array", "reason"),
    [
        (None, "at least one axis"),
        (np.array(3.0), "at least one axis"),
        (np.array([{}, {}]), "Python objects"),
    ],
)
def test_one_process_refuses_what_several_would_refuse(array: Any, reason: str) -> None:
    """A program that runs on one rank does not fail on two for its arrays."""
    driver = MPIDriver()
    with pytest.raises(ValueError, match=reason):
        driver.scatter_workload(array)
    with pytest.raises(ValueError, match=reason):
        driver.gather_results(array)


def test_the_barrier_of_one_process_returns_at_once() -> None:
    """There is nobody to wait for, so the call comes back."""
    MPIDriver().barrier()
