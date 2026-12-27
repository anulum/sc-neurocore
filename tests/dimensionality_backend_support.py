# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Comparison of the dimensionality backends with the Python code

"""Comparison of one backend of the three dimensionality functions with the Python code."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sc_neurocore.analysis.spike_stats.dimensionality import (
    demixed_pca,
    factor_analysis,
    spike_train_pca,
)

#: Numbers of neurons, from fewer than the components asked for to more than the conditions.
NEURONS = (2, 3, 8)


def assert_backend_agrees(backend: str, n_neurons: int) -> None:
    """Compare components, demixed components and factors of random counts with Python.

    Parameters
    ----------
    backend : str
        Name of the backend. The test is skipped where it is not installed.
    n_neurons : int
        Number of neurons.
    """
    rng = np.random.default_rng(n_neurons)
    rates = rng.uniform(0.5, 4.0, size=(n_neurons, 3, 1))
    trains = [list(rng.poisson(rates[:, c], size=(n_neurons, 60))) for c in range(3)]
    conditions = dict(enumerate(trains))
    try:
        got = [spike_train_pca(trains[0], 3, 4, backend=backend)]
    except RuntimeError as missing:
        pytest.skip(str(missing))
    got.append(demixed_pca(conditions, 2, 4, backend=backend))
    wanted = [spike_train_pca(trains[0], 3, 4), demixed_pca(conditions, 2, 4)]
    for n_factors in (1, 2, 3):
        got.append(factor_analysis(trains[1], n_factors, 4, 25, backend=backend))
        wanted.append(factor_analysis(trains[1], n_factors, 4, 25))
    for backend_values, python_values in zip(got, wanted, strict=True):
        _assert_same(backend_values, python_values)


def assert_backend_knows_the_limits(backend: str) -> None:
    """Compare demixed components of a neuron given twice and of counts that never change.

    Parameters
    ----------
    backend : str
        Name of the backend. The test is skipped where it is not installed.
    """
    rng = np.random.default_rng(77)
    twice = {c: [train, rng.poisson(2.0 + c, 40), train] for c, train in enumerate(_ramps())}
    constant = {c: [np.ones(8, dtype=np.int64)] * 2 for c in range(2)}
    for conditions in (twice, constant):
        try:
            got = demixed_pca(conditions, 1, 2, backend=backend)
        except RuntimeError as missing:
            pytest.skip(str(missing))
        _assert_same(got, demixed_pca(conditions, 1, 2))


def _ramps() -> list[np.ndarray[Any, Any]]:
    """Give counts that rise with the condition and with the time."""
    return [np.arange(40) // 10 * (1 + c) + 3 * c for c in range(3)]


def _assert_same(
    got: tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]],
    wanted: tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]],
) -> None:
    """Compare two results to ten digits of values of the order one."""
    for one, other in zip(got, wanted, strict=True):
        np.testing.assert_allclose(one, other, rtol=1e-8, atol=1e-8)
