# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Repeated spike patterns with lags

"""The pattern search on planted patterns, on independent trains and against a chance worked out."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sc_neurocore.analysis.spike_stats import spade_detect
from tests.spade_gpfa_support import _sync_trains


def planted(
    lags: list[int | None], occurrences: int, *, rate: float = 0.005, seed: int = 0
) -> list[np.ndarray[Any, Any]]:
    """Return Poisson trains of 3000 steps with a pattern; a neuron without a lag takes no part.

    The occurrences are evenly spaced and start in the middle of a bin of 5 steps; the lags count
    in bins.
    """
    generator = np.random.default_rng(seed)
    trains = list((generator.random((len(lags), 3000)) < rate).astype(np.int8))
    starts = np.linspace(100, 2800, occurrences).astype(int) // 5 * 5 + 2
    for train, lag in zip(trains, lags):
        if lag is not None:
            train[starts + 5 * lag] = 1
    return trains


def test_synchronous_spikes_are_found() -> None:
    """Three of five neurons fire together 20 times: this pattern is the only one."""
    results = spade_detect(_sync_trains(n_neurons=5, n_steps=2000, sync_every=100), max_lag=4)
    assert [(r["neurons"], r["lags"], r["count"]) for r in results] == [([0, 1, 2], [0, 0, 0], 20)]


@pytest.mark.parametrize("lags", [[0, 3, 6, None], [6, None, 3, 0], [None, 2, 0, 2]])
def test_a_pattern_needs_no_synchronous_spikes(lags: list[int | None]) -> None:
    """The lags count from the first spike of the pattern, whichever neuron fires it."""
    found = spade_detect(planted(lags, 15), max_lag=6)
    assert len(found) == 1
    neurons = [i for i, lag in enumerate(lags) if lag is not None]
    assert found[0]["neurons"] == neurons
    assert found[0]["lags"] == [lags[i] for i in neurons]
    assert found[0]["count"] >= 15


def test_the_window_limits_the_lag() -> None:
    """A lag of 6 bins lies outside a window with lags up to 5."""
    trains = planted([0, 6], 15)
    assert spade_detect(trains, max_lag=5) == []
    assert [r["lags"] for r in spade_detect(trains, max_lag=6)] == [[0, 6]]


def test_the_chance_counts_every_lag() -> None:
    """The p-value is the chance that dithered spikes meet at any lag, not at the found one."""
    first, second = np.zeros((2, 200), dtype=np.int8)
    first[[50, 125]] = 1
    second[[65, 140]] = 1
    # A spike at the start of a bin moves by -25 to 25 steps, so by -5 to 5 bins.
    move = np.array([5] * 10 + [1]) / 51
    apart = np.convolve(move, move[::-1])
    # The bins lie 3 apart and lags up to 10 are searched: moves apart of -13 to 7 bins count.
    chance = np.sum(apart[: 10 + 7 + 1] ** 2)
    found = spade_detect(
        [first, second], min_support=2, n_surrogates=1000, alpha=0.5, max_lag=10, seed=1
    )
    assert [(r["neurons"], r["lags"], r["count"]) for r in found] == [([0, 1], [0, 3], 2)]
    # Four standard deviations of a share of 1000.
    error = 4 * np.sqrt(chance * (1 - chance) / 1000)
    assert found[0]["p_value"] == pytest.approx(chance, abs=error + 1 / 1001)


def test_independent_trains_rarely_give_a_pattern() -> None:
    """At a level of 5 % at most 5 % of independent groups give any pattern."""
    generator = np.random.default_rng(99)
    found = [
        bool(spade_detect(list(group), n_surrogates=40, max_lag=4, seed=seed))
        for seed, group in enumerate(generator.random((30, 3, 1500)) < 0.02)
    ]
    # More than 5 of 30 have a probability below 0.4 %.
    assert sum(found) <= 5


def test_a_part_that_also_occurs_alone_is_kept() -> None:
    """Two neurons of a pattern that also fire together 20 times without the third are a pattern."""
    trains = planted([0, 1, 2], 15)
    alone = np.arange(20) * 125 + 180
    trains[0][alone] = 1
    trains[1][alone + 5] = 1
    found = spade_detect(trains, max_lag=2)
    assert [(r["neurons"], r["lags"]) for r in found] == [([0, 1], [0, 1]), ([0, 1, 2], [0, 1, 2])]
    assert found[0]["count"] >= 35
    assert found[1]["count"] >= 15


@pytest.mark.parametrize(
    ("occurrences", "seed", "counts", "stays"),
    [
        # Three spikes with 5 occurrences are not rare in these surrogates, so 21 spikes beat 20.
        (5, 0, [7, 5], [0, 1, 2]),
        # Here they are rare, and the fourth neuron belongs to the pattern.
        (5, 1, [7, 5], [0, 1, 2, 3]),
        # Both cover 24 spikes: the larger pattern stays.
        (6, 0, [8, 6], [0, 1, 2, 3]),
    ],
)
def test_of_two_nested_patterns_one_explains_the_other(
    occurrences: int, seed: int, counts: list[int], stays: list[int]
) -> None:
    """Of four neurons, three of which meet twice more, only one group is a pattern."""
    trains = planted([0, 0, 0, 0, None], occurrences, rate=0.02, seed=seed)
    for train in trains[:3]:
        train[262] = 1
    bins = np.array(trains).reshape(5, -1, 5).any(axis=2)
    assert [np.count_nonzero(bins[:size].all(axis=0)) for size in (3, 4)] == counts
    found = spade_detect(trains, max_lag=0)
    assert [(r["neurons"], r["count"]) for r in found] == [(stays, counts[len(stays) - 3])]


def test_a_group_above_the_largest_size_shows_its_parts() -> None:
    """With at most two spikes in a pattern three synchronous neurons give their three pairs."""
    found = spade_detect(planted([0, 0, 0, None], 15), max_pattern_size=2, max_lag=1)
    assert sorted(r["neurons"] for r in found) == [[0, 1], [0, 2], [1, 2]]


def test_a_shorter_train_is_silent_after_its_end() -> None:
    """Cutting a train after its last spike changes nothing."""
    trains = planted([0, 2, None], 15)
    cut = [trains[0], trains[1], trains[2][: np.flatnonzero(trains[2])[-1] + 1]]
    count = [spade_detect(group, max_lag=2)[0]["count"] for group in (trains, cut)]
    assert count[0] == count[1]


def test_too_little_to_look_at() -> None:
    """No train, one train, trains below one bin and rare spikes give no pattern."""
    short = np.ones(3, dtype=np.int8)
    assert spade_detect([]) == []
    assert spade_detect([np.ones(100, dtype=np.int8)]) == []
    assert spade_detect([short, short], bin_ms=5.0) == []
    assert spade_detect(planted([0, 0], 15), min_support=100) == []


@pytest.mark.parametrize(
    ("limits", "message"),
    [
        ({"min_support": 1}, "^min_support and max_pattern_size must be at least 2"),
        ({"max_pattern_size": 1}, "^min_support and max_pattern_size must be at least 2"),
        ({"max_lag": -1}, "^min_support and max_pattern_size must be at least 2"),
        ({"alpha": 0.0}, "^alpha must lie between 0 and 1"),
        ({"alpha": 1.0}, "^alpha must lie between 0 and 1"),
        ({"n_surrogates": 38}, "^38 surrogates cannot make a pattern significant.*at least 39$"),
    ],
)
def test_a_search_without_a_possible_result_is_refused(
    limits: dict[str, Any], message: str
) -> None:
    """Two pattern sizes at 5 % need a share of 1 in 40, so 39 surrogates beside the data."""
    with pytest.raises(ValueError, match=message):
        spade_detect(planted([0, 0, 0], 15), **limits)
