# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The engine's surrogates and point processes against the Python functions

"""Surrogates and point processes of the engine against the Python functions.

The engine draws from another generator than NumPy. Compared is what no draw changes, and the
distribution of the rest: with its closed form where there is one, and with Python otherwise.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sc_neurocore.analysis import spike_stats
from tests.engine_requirement import require_engine

engine = require_engine()


def _train_of(intervals: list[int] | np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """Return a train that starts and ends with a spike and has these intervals in steps."""
    times = np.concatenate([[0], np.cumsum(intervals)])
    train = np.zeros(times[-1] + 1, dtype=np.int32)
    train[times] = 1
    return train


def _moves(name: str, train: np.ndarray[Any, Any], **limits: float) -> list[np.ndarray[Any, Any]]:
    """Return how far 1000 seeds move every spike (seeds by spikes), in the engine and in Python."""
    functions = (getattr(engine, f"py_{name}"), getattr(spike_stats, name))
    times = [[np.flatnonzero(f(train, seed=k, **limits)) for k in range(1000)] for f in functions]
    return [np.array(places) - np.flatnonzero(train) for places in times]


def _assert_same_distribution(one: np.ndarray[Any, Any], other: np.ndarray[Any, Any]) -> None:
    """Compare two samples of 1000 whole numbers by the largest distance of their distributions."""
    values = np.arange(min(one.min(), other.min()), max(one.max(), other.max()) + 1)
    shares = [np.searchsorted(np.sort(sample), values, "right") / 1000 for sample in (one, other)]
    # The limit of Kolmogorov and Smirnov for two samples at a level of 1e-6.
    assert np.abs(shares[0] - shares[1]).max() <= np.sqrt(np.log(2 / 1e-6) / 1000)


def test_shuffled_intervals_are_those_of_the_train() -> None:
    """The intervals stay in another order, and the first of them is any of them."""
    train = _train_of(np.arange(1, 31))
    surrogate = engine.py_surrogate_isi_shuffle(train, 3)
    intervals = np.diff(np.flatnonzero(surrogate))
    assert surrogate.size == train.size
    assert not np.array_equal(intervals, np.arange(1, 31))
    assert np.array_equal(np.sort(intervals), np.arange(1, 31))
    rust, python = _moves("surrogate_isi_shuffle", train)
    _assert_same_distribution(rust[:, 1], python[:, 1])
    pair = np.array([0, 1, 0, 1, 0], dtype=np.int32)
    assert engine.py_surrogate_isi_shuffle(pair).tolist() == pair.tolist()


@pytest.mark.parametrize(("dither_ms", "dt"), [(5.0, 0.001), (0.3, 0.0001), (0.9, 0.001)])
def test_dithered_spikes_move_as_in_python(dither_ms: float, dt: float) -> None:
    """A spike reaches the whole steps of the duration to both sides, each equally often."""
    rust, python = _moves("surrogate_dither", _train_of([50, 50]), dither_ms=dither_ms, dt=dt)
    assert (rust.min(), rust.max()) == (python.min(), python.max())
    # At the start and the end of the train a spike has nowhere to go but inside.
    for spike in range(3):
        _assert_same_distribution(rust[:, spike], python[:, spike])


@pytest.mark.parametrize(
    ("intervals", "dither_ms", "dt"),
    [
        ([20, 60, 200, 15], 10.0, 0.001),
        ([20, 60, 20, 60, 22, 57, 21, 60, 30, 30], 10.0, 0.001),
        ([150, 180, 160, 170, 190], 3.0, 0.0005),
        ([150, 150, 85], 10.0, 0.001),
        ([12, 14, 10, 13], 10.0, 0.001),
    ],
)
def test_joint_intervals_move_the_spikes_as_in_python(
    intervals: list[int], dither_ms: float, dt: float
) -> None:
    """Every spike, of the half that moves first and of the other, has the distribution of Python."""
    train = _train_of(intervals)
    rust, python = _moves("surrogate_joint_isi", train, dither_ms=dither_ms, dt=dt)
    assert rust.any(axis=0).tolist() == [False] + [True] * (len(intervals) - 1) + [False]
    for spike in range(len(intervals) + 1):
        _assert_same_distribution(rust[:, spike], python[:, spike])


def test_joint_intervals_keep_the_ends_and_the_shortest_interval() -> None:
    """No spike is lost or moves too far, and two spikes come back as they are."""
    train = _train_of(np.random.default_rng(1).integers(4, 160, size=300))
    times = np.flatnonzero(train)
    for seed in range(5):
        surrogate = np.flatnonzero(engine.py_surrogate_joint_isi(train, seed))
        moves = surrogate - times
        assert not moves[[0, -1]].any()
        assert moves.min() == -10 and moves.max() == 10
        assert np.diff(surrogate).min() >= np.diff(times).min()
    assert engine.py_surrogate_joint_isi(_train_of([7])).tolist() == _train_of([7]).tolist()


def test_shuffled_bins_and_shifted_trains() -> None:
    """Every bin keeps its count, and a shift goes round the end with each step equally often."""
    train = (np.random.default_rng(4).random(95) < 0.3).astype(np.int32)
    surrogate = engine.py_surrogate_bin_shuffling(train, 10, 1)
    starts = np.arange(0, 95, 10)
    assert not np.array_equal(surrogate, train)
    assert np.array_equal(np.add.reduceat(surrogate, starts), np.add.reduceat(train, starts))
    rolled = [np.roll(train, shift).tolist() for shift in range(-3, 4)]
    drawn = [
        rolled.index(engine.py_surrogate_spike_train_shifting(train, 3, seed).tolist())
        for seed in range(700)
    ]
    # Five standard deviations of a count of 100.
    assert np.abs(np.bincount(drawn, minlength=7) - 100).max() <= 50
    empty = np.zeros(0, dtype=np.int32)
    assert engine.py_surrogate_spike_train_shifting(empty).size == 0
    assert engine.py_surrogate_bin_shuffling(empty).size == 0


@pytest.mark.parametrize(
    ("name", "parameters"),
    [
        ("homogeneous_poisson", (50.0,)),
        ("gamma_process", (50.0, 4.0)),
        ("gamma_process", (50.0, 0.5)),
        ("compound_poisson_process", (10.0, 3.0)),
    ],
)
def test_the_processes_have_the_rate_of_python(name: str, parameters: tuple[float, ...]) -> None:
    """Trains of 10 s have the same mean number of spikes and the same spread of it."""
    counts = np.array(
        [
            [function(*parameters, 10.0, 0.001, seed).sum() for seed in range(400)]
            for function in (getattr(engine, f"py_{name}"), getattr(spike_stats, name))
        ]
    )
    mean, spread = counts.mean(axis=1), counts.std(axis=1, ddof=1)
    # Five standard deviations of a difference of two means, and of the logarithm of two spreads.
    assert abs(mean[0] - mean[1]) <= 5 * np.hypot(*spread) / np.sqrt(400)
    assert abs(np.log(spread[0] / spread[1])) <= 5 / np.sqrt(400)


def test_the_processes_have_the_length_of_python() -> None:
    """The whole steps of 0.3 s at 0.1 s are three, and a rate of zero is silence."""
    for name, rates in (
        ("homogeneous_poisson", (0.0,)),
        ("gamma_process", (0.0, 1.0)),
        ("compound_poisson_process", (0.0, 2.0)),
        ("compound_poisson_process", (5.0, 0.0)),
    ):
        got = getattr(engine, f"py_{name}")(*rates, 0.3, 0.1)
        assert got.tolist() == getattr(spike_stats, name)(*rates, 0.3, 0.1).tolist() == [0.0] * 3


def test_unusable_input_is_refused() -> None:
    """Durations, shapes, bursts, bins and shifts without a meaning give an error."""
    train = _train_of([3, 4, 5])
    for duration, dt in ((-1.0, 0.001), (1.0, 0.0), (float("nan"), 0.001)):
        for library, prefix in ((engine, "py_"), (spike_stats, "")):
            for name, arguments in (
                ("surrogate_dither", (train, duration, dt)),
                ("surrogate_joint_isi", (train, 0, duration, dt)),
                ("homogeneous_poisson", (5.0, duration, dt)),
                ("gamma_process", (5.0, 2.0, duration, dt)),
                ("compound_poisson_process", (5.0, 2.0, duration, dt)),
            ):
                with pytest.raises(ValueError, match="^cannot count steps of"):
                    getattr(library, prefix + name)(*arguments)
    calls: list[tuple[str, tuple[Any, ...]]] = [
        ("gamma_process", (5.0, 0.0, 1.0)),
        ("gamma_process", (5.0, -1.5, 1.0)),
        ("gamma_process", (float("inf"), 2.0, 1.0)),
        ("compound_poisson_process", (5.0, -1.0, 1.0)),
        ("surrogate_bin_shuffling", (train, 0)),
        ("surrogate_spike_train_shifting", (train, -1)),
    ]
    for name, arguments in calls:
        with pytest.raises(ValueError) as python:
            getattr(spike_stats, name)(*arguments)
        with pytest.raises(ValueError) as got:
            getattr(engine, f"py_{name}")(*arguments)
        assert str(got.value) == str(python.value)
    for name in ("isi_shuffle", "dither", "joint_isi", "bin_shuffling", "spike_train_shifting"):
        with pytest.raises(ValueError, match="^binary_train must be contiguous"):
            getattr(engine, f"py_surrogate_{name}")(train[::2])
