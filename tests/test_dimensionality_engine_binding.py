# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The engine's dimensionality reduction against the Python functions

"""The engine's functions on spike trains against the Python functions of the same name."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sc_neurocore.analysis import spike_stats
from tests.engine_requirement import require_engine

engine = require_engine()


def _trains(n_neurons: int, steps: int, seed: int) -> list[np.ndarray[Any, Any]]:
    """Draw one train of spike counts per neuron with rates of their own."""
    rng = np.random.default_rng(seed)
    return [
        rng.poisson(rng.uniform(0.1, 0.6), steps + i).astype(np.int32) for i in range(n_neurons)
    ]


@pytest.mark.parametrize(("n_neurons", "bin_size"), [(1, 7), (2, 10), (6, 7)])
def test_components_and_factors_have_the_values_of_python(n_neurons: int, bin_size: int) -> None:
    """Principal components, demixed components and factors agree for trains of unequal length."""
    conditions = [_trains(n_neurons, 400, seed) for seed in (1, 2, 3)]
    trains = conditions[0]
    pairs = [
        (
            engine.py_spike_train_pca(trains, 3, bin_size),
            spike_stats.spike_train_pca(trains, 3, bin_size),
        ),
        (
            engine.py_demixed_pca(conditions, 2, bin_size),
            spike_stats.demixed_pca(dict(enumerate(conditions)), 2, bin_size),
        ),
        (
            engine.py_factor_analysis(trains, 2, bin_size, 20),
            spike_stats.factor_analysis(trains, 2, bin_size, 20),
        ),
    ]
    for got, wanted in pairs:
        for one, other in zip(got, wanted, strict=True):
            np.testing.assert_allclose(one, other.ravel(), rtol=1e-8, atol=1e-8)


def test_the_defaults_are_those_of_python() -> None:
    """Three components of ten steps per bin and fifty iterations need no arguments."""
    trains, others = _trains(5, 300, 8), _trains(5, 300, 9)
    for got, wanted in (
        (engine.py_spike_train_pca(trains), spike_stats.spike_train_pca(trains)),
        (engine.py_demixed_pca([trains, others]), spike_stats.demixed_pca({0: trains, 1: others})),
        (engine.py_factor_analysis(trains), spike_stats.factor_analysis(trains)),
    ):
        for one, other in zip(got, wanted, strict=True):
            np.testing.assert_allclose(one, other.ravel(), rtol=1e-8, atol=1e-8)


def test_every_second_step_of_an_array_is_read_as_such() -> None:
    """A view with strides and a matrix in column order give the values of their copies."""
    wide = _trains(3, 600, 5)
    views, copies = [train[::2] for train in wide], [train[::2].copy() for train in wide]
    np.testing.assert_array_equal(
        engine.py_spike_train_pca(views)[0], engine.py_spike_train_pca(copies)[0]
    )
    matrix = np.random.default_rng(6).normal(size=(3, 20))
    for function in (engine.py_pca_components, engine.py_factor_loadings):
        np.testing.assert_array_equal(function(np.asfortranarray(matrix))[0], function(matrix)[0])


def test_nothing_to_reduce() -> None:
    """No trains and fewer than two conditions with trains give empty arrays."""
    trains = _trains(2, 50, 4)
    for got in (
        engine.py_spike_train_pca([]),
        engine.py_factor_analysis([]),
        engine.py_demixed_pca([]),
        engine.py_demixed_pca([trains, []]),
    ):
        assert got[0].size == 0 and got[1].size == 0


def test_conditions_with_other_neurons_are_refused() -> None:
    """The message names the numbers of trains as the Python function does."""
    trains = _trains(2, 50, 4)
    message = r"every condition needs the trains of the same neurons, got \[2, 1\] trains"
    with pytest.raises(ValueError, match=message):
        engine.py_demixed_pca([trains, trains[:1]])
    with pytest.raises(ValueError, match=message):
        spike_stats.demixed_pca({0: trains, 1: trains[:1]})
