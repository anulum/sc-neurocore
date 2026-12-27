# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Surrogates within the joint distribution of neighbouring intervals

"""The joint-interval surrogate against the distribution of moves that Louis et al. 2010 define."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sc_neurocore.analysis.spike_stats import surrogate_joint_isi


def train_of(intervals: list[int] | np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """Return a train that starts and ends with a spike and has these intervals in steps."""
    times = np.concatenate([[0], np.cumsum(intervals)])
    train = np.zeros(times[-1] + 1, dtype=np.int8)
    train[times] = 1
    return train


def intervals_of(train: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """Return the intervals between the spikes in steps."""
    return np.diff(np.flatnonzero(train))


def serial_correlation(intervals: np.ndarray[Any, Any]) -> float:
    """Return the correlation of each interval with the next one."""
    return float(np.corrcoef(intervals[:-1], intervals[1:])[0, 1])


@pytest.mark.parametrize(("dither_ms", "dt"), [(10.0, 0.001), (3.0, 0.0005), (0.0, 0.001)])
def test_every_spike_stays_near_its_place(dither_ms: float, dt: float) -> None:
    """No spike is lost, the ends stay, and none moves further than it may or past another."""
    train = train_of(np.random.default_rng(1).integers(4, 160, size=300))
    before = train.copy()
    moves = np.concatenate(
        [
            np.flatnonzero(surrogate_joint_isi(train, seed, dither_ms, dt)) - np.flatnonzero(train)
            for seed in range(5)
        ]
    )
    reach = round(dither_ms / (dt * 1000))
    assert (moves.min(), moves.max()) == (-reach, reach)
    assert np.all(moves.reshape(5, -1)[:, [0, -1]] == 0)
    assert np.array_equal(train, before)


def test_the_refractory_time_stays() -> None:
    """No interval of the surrogate is shorter than the shortest one of the train."""
    generator = np.random.default_rng(2)
    train = train_of(5 + generator.geometric(0.05, size=2000))
    assert intervals_of(train).min() == 6
    assert intervals_of(surrogate_joint_isi(train)).min() >= 6


def test_short_and_long_intervals_still_alternate() -> None:
    """Intervals of 20 and 60 ms in turn keep their serial correlation near -1."""
    train = train_of([20, 60] * 200)
    surrogate = surrogate_joint_isi(train)
    assert not np.array_equal(surrogate, train)
    # Moves have a variance of about 9 steps, so intervals gain 18 on the 400 of the alternation.
    assert serial_correlation(intervals_of(surrogate)) < -0.9


def test_a_spike_moves_as_the_smoothed_histogram_says() -> None:
    """With one pair (20, 60) in reach the Gaussian of 3 ms gives p(t) in proportion to exp(-t^2 / 9)."""
    train = train_of([20, 60, 200, 5])
    draws = [int(np.flatnonzero(surrogate_joint_isi(train, seed))[1]) - 20 for seed in range(3000)]
    moves = np.arange(-10, 11)
    share = np.exp(-(moves**2) / 9.0)
    expected = 3000 * share / share.sum()
    counts = np.array([draws.count(move) for move in range(-10, 11)])
    # Five standard deviations of a count, and one spike for the empty tails.
    assert np.all(np.abs(counts - expected) <= 5 * np.sqrt(expected) + 1)


def test_the_histogram_enters_with_its_square_root() -> None:
    """Four pairs (20, 60) and one (60, 20): a spike lands at the rarer place with p = 1/3."""
    gap = [200, 5, 200, 200, 200, 200]
    train = train_of([20, 60, *gap] * 4 + [60, 20, *gap])
    middle = np.flatnonzero(train)[1::8]
    before = np.array([20, 20, 20, 20, 60])
    late = [
        train_times[1::8] - (middle - before) > 40
        for train_times in (
            np.flatnonzero(surrogate_joint_isi(train, seed, dither_ms=50.0)) for seed in range(300)
        )
    ]
    # Four standard deviations of a share of 1500 draws; without the root it would be 1/5.
    assert np.mean(late) == pytest.approx(1 / 3, abs=4 * np.sqrt(2 / 9 / 1500))


def test_a_spike_between_long_intervals_moves_anywhere() -> None:
    """Outside the histogram of 100 ms each of the 21 moves has the same probability."""
    train = train_of([150, 150, 5])
    draws = [int(np.flatnonzero(surrogate_joint_isi(train, seed))[1]) - 150 for seed in range(2100)]
    counts = np.array([draws.count(move) for move in range(-10, 11)])
    assert counts.sum() == 2100
    # Five standard deviations of a count of 100.
    assert np.all(np.abs(counts - 100) <= 50)


@pytest.mark.parametrize("spikes", [0, 1, 2])
def test_too_few_spikes_come_back_as_a_copy(spikes: int) -> None:
    """Without a spike between two others nothing can move."""
    train = np.zeros(30, dtype=np.int8)
    train[5 : 5 + spikes] = 1
    surrogate = surrogate_joint_isi(train)
    assert np.array_equal(surrogate, train)
    assert surrogate is not train
