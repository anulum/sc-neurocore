# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The engine's order of spike trains against the Python functions

"""Directionality, train order and cumulants of the compiled engine against the Python functions."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sc_neurocore.analysis import spike_stats
from tests.engine_requirement import require_engine

engine = require_engine()


def _trains(seed: int) -> list[np.ndarray[Any, Any]]:
    """Draw unsorted trains of several sizes, one that follows another closely, and a silent one."""
    rng = np.random.default_rng(seed)
    trains = [rng.uniform(-0.2, 2.2, size) for size in (1, 25, 40, 90)]
    trains.append(trains[2] + rng.normal(0.004, 0.004, 40))
    return [*trains, np.array([])]


@pytest.mark.parametrize("seed", [3, 59, 71])
@pytest.mark.parametrize(("t_start", "t_end"), [(0.0, 2.0), (-1.0, 3.0), (0.5, 0.9)])
def test_directionality_and_order_have_the_values_of_python(
    seed: int, t_start: float, t_end: float
) -> None:
    """All pairs of random trains agree, for the whole recording and for a part of it."""
    trains = _trains(seed)
    for first in trains:
        for second in trains:
            python = spike_stats.spike_directionality(first, second, t_start, t_end)
            got = engine.py_spike_directionality(first, second, t_start, t_end)
            assert got == pytest.approx(python, abs=1e-12)
    order = engine.py_spike_train_order(trains, t_start, t_end)
    python_order = spike_stats.spike_train_order(trains, t_start, t_end)
    np.testing.assert_allclose(order, python_order, rtol=0.0, atol=1e-12)
    assert order.any()


def test_the_order_of_three_trains_has_the_published_values() -> None:
    """The trains and sums of the tests of PySpike, the package of the authors of the method."""
    first, second = np.array([100.0, 200.0, 300.0]), np.array([105.0, 205.0, 300.0])
    trains = [first, second, np.array([105.0, 195.0, 500.0])]
    sums = np.array([[0.0, 2.0, 0.0], [-2.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    order = engine.py_spike_train_order(trains, 0.0, 1000.0)
    np.testing.assert_allclose(order, sums / 3, rtol=0.0, atol=1e-12)
    assert engine.py_spike_directionality(first, second, 0.0, 1000.0) == pytest.approx(2 / 3)


def test_trains_without_a_common_event_have_no_order() -> None:
    """The spike of the first train lies between those of the second one, but far from both."""
    assert engine.py_spike_directionality(np.array([0.5]), np.array([0.1, 0.2, 0.7, 0.8])) == 0.0


def test_fewer_than_two_trains_have_no_pair() -> None:
    """No train gives an empty matrix and one train a single zero, as in Python."""
    for trains in ([], [np.array([0.1])]):
        python = spike_stats.spike_train_order(trains)
        got = engine.py_spike_train_order(trains)
        assert got.shape == python.shape
        assert not got.any()


@pytest.mark.parametrize(("steps", "max_lag"), [(1000, 20), (64, 7), (5, 8), (1, 3)])
def test_the_cumulant_has_the_values_of_python(steps: int, max_lag: int) -> None:
    """Random trains agree at all lags, those beyond the train included."""
    train = (np.random.default_rng(steps).random(steps) < 0.2).astype(np.int32)
    python = spike_stats.cubic_higher_order(train, max_lag=max_lag)
    got = engine.py_cubic_higher_order(train, max_lag=max_lag)
    np.testing.assert_allclose(got, python, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize(
    ("times", "t_end"), [([0.1], 0.0), ([0.1], np.nan), ([np.nan], 1.0), ([0.1, np.inf], 1.0)]
)
def test_the_engine_refuses_what_python_refuses(times: list[float], t_end: float) -> None:
    """A recording without a length and times that are no numbers have the message of Python."""
    train = np.array(times)
    for name, arguments in (
        ("spike_directionality", (train, np.array([0.1]))),
        ("spike_directionality", (np.array([0.1]), train)),
        ("spike_train_order", ([train],)),
        ("spike_train_order", ([np.array([0.1]), train],)),
    ):
        with pytest.raises(ValueError) as python:
            getattr(spike_stats, name)(*arguments, 0.0, t_end)
        with pytest.raises(ValueError) as refused:
            getattr(engine, f"py_{name}")(*arguments, 0.0, t_end)
        assert str(refused.value) == str(python.value)
