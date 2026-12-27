# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The engine's pattern search against the Python function

"""The pattern search of the engine against the Python function and a chance worked out."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sc_neurocore.analysis import spike_stats
from tests.engine_requirement import require_engine

engine = require_engine()


def _planted(
    lags: list[int | None], occurrences: int, seed: int, rate: float = 0.005
) -> list[np.ndarray[Any, Any]]:
    """Draw trains of 3000 steps with a pattern; a neuron without a lag takes no part.

    The occurrences start in the middle of a bin of 5 steps; the lags count in bins.
    """
    rng = np.random.default_rng(seed)
    trains = list((rng.random((len(lags), 3000)) < rate).astype(np.int32))
    starts = np.linspace(100, 2800, occurrences).astype(int) // 5 * 5 + 2
    for train, lag in zip(trains, lags, strict=True):
        if lag is not None:
            train[starts + 5 * lag] = 1
    return trains


def _without_chance(patterns: list[dict[str, Any]]) -> list[tuple[list[int], list[int], int]]:
    """Return what the surrogates do not change: the neurons, the lags and the counts."""
    return [(p["neurons"], p["lags"], p["count"]) for p in patterns]


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize(
    "lags", [[0, 0, 0, None], [0, 3, 6, None], [6, None, 3, 0], [None, 2, 0, 2], [4, 1, 0, 3]]
)
def test_planted_patterns_are_those_of_python(lags: list[int | None], seed: int) -> None:
    """The neurons, the lags and the number of occurrences of a frequent pattern agree."""
    trains = _planted(lags, 20, seed)
    trains[3] = trains[3][:2990]
    # Patterns with fewer occurrences can lie at the level, where the draws decide.
    python = _without_chance(spike_stats.spade_detect(trains, min_support=5, max_lag=6))
    assert _without_chance(engine.py_spade_detect(trains, min_support=5, max_lag=6)) == python
    neurons = [i for i, lag in enumerate(lags) if lag is not None]
    assert python[0][:2] == (neurons, [lags[i] for i in neurons])


def test_the_limits_mean_the_same() -> None:
    """The largest size, the window, the bin and the fewest occurrences change both alike."""
    trains = _planted([0, 1, 2, None], 20, seed=5)
    alone = np.arange(20) * 125 + 180
    trains[0][alone] = trains[1][alone + 5] = 1
    limits: list[dict[str, Any]] = [
        {},
        {"max_lag": 0},
        {"max_lag": 2},
        {"max_lag": 2, "max_pattern_size": 2},
        {"max_lag": 2, "min_support": 25},
        {"max_lag": 2, "min_support": 1000},
        {"max_lag": 4, "bin_ms": 2.5, "dt": 0.0005},
        {"max_lag": 1, "bin_ms": 10.0},
        {"max_lag": 2, "n_surrogates": 59, "seed": 3},
    ]
    sizes = []
    for limit in limits:
        python = _without_chance(spike_stats.spade_detect(trains, **limit))
        assert _without_chance(engine.py_spade_detect(trains, **limit)) == python
        sizes.append(len(python))
    assert sizes[2] == 2 and sizes[5] == 0


def test_the_chance_counts_every_lag() -> None:
    """The p-value is the chance that dithered spikes meet at any lag, not at the found one."""
    first, second = np.zeros((2, 200), dtype=np.int32)
    first[[50, 125]] = 1
    second[[65, 140]] = 1
    # A spike at the start of a bin moves by -25 to 25 steps, so by -5 to 5 bins.
    move = np.array([5] * 10 + [1]) / 51
    apart = np.convolve(move, move[::-1])
    # The bins lie 3 apart and lags up to 10 are searched: moves apart of -13 to 7 bins count.
    chance = np.sum(apart[: 10 + 7 + 1] ** 2)
    found = engine.py_spade_detect(
        [first, second], min_support=2, n_surrogates=1000, alpha=0.5, max_lag=10, seed=1
    )
    assert _without_chance(found) == [([0, 1], [0, 3], 2)]
    # Four standard deviations of a share of 1000.
    error = 4 * np.sqrt(chance * (1 - chance) / 1000)
    assert found[0]["p_value"] == pytest.approx(chance, abs=error + 1 / 1001)


def test_the_p_value_of_a_pattern_is_that_of_python() -> None:
    """Busy neurons give patterns that are not rare, and both generators say how rare."""
    trains = _planted([0, 2], 6, seed=0, rate=0.02)
    python, rust = [
        search(trains, n_surrogates=400, alpha=0.9, max_lag=2)
        for search in (spike_stats.spade_detect, engine.py_spade_detect)
    ]
    assert _without_chance(python) == _without_chance(rust)
    assert any(p["p_value"] > 0.05 for p in python)
    for one, other in zip(python, rust, strict=True):
        # Five standard deviations of the difference of two shares of 400.
        error = 5 * np.sqrt(2 * one["p_value"] * (1 - one["p_value"]) / 400)
        assert one["p_value"] == pytest.approx(other["p_value"], abs=error + 2 / 401)


def test_independent_trains_rarely_give_a_pattern() -> None:
    """At a level of 5 % at most 5 % of independent groups give any pattern."""
    rng = np.random.default_rng(99)
    groups = (rng.random((200, 3, 1500)) < 0.02).astype(np.int32)
    found = [
        bool(engine.py_spade_detect(list(group), n_surrogates=40, max_lag=4, seed=seed))
        for seed, group in enumerate(groups)
    ]
    # Four standard deviations of a share of 200.
    assert np.mean(found) <= 0.05 + 4 * np.sqrt(0.05 * 0.95 / 200)


def test_too_little_to_look_at() -> None:
    """No train, one train, trains below one bin and rare spikes give no pattern."""
    short = np.ones(3, dtype=np.int32)
    assert engine.py_spade_detect([]) == []
    assert engine.py_spade_detect([np.ones(100, dtype=np.int32)]) == []
    assert engine.py_spade_detect([short, short]) == []
    assert engine.py_spade_detect(_planted([0, 0], 15, seed=0), min_support=1000) == []


@pytest.mark.parametrize(
    "limits",
    [
        {"min_support": 1},
        {"max_pattern_size": -1},
        {"max_lag": -1},
        {"alpha": 0.0},
        {"alpha": 1.0},
        {"n_surrogates": 38},
        {"n_surrogates": 0},
    ],
)
def test_a_search_without_a_possible_result_is_refused_as_in_python(limits: dict[str, Any]) -> None:
    """Both languages give the same message for limits with which no pattern can be found."""
    trains = _planted([0, 0, 0], 15, seed=0)
    with pytest.raises(ValueError) as python:
        spike_stats.spade_detect(trains, **limits)
    with pytest.raises(ValueError) as rust:
        engine.py_spade_detect(trains, **limits)
    assert str(rust.value) == str(python.value)


def test_a_useless_bin_or_train_is_refused() -> None:
    """A step without a length and a train that is not one block give an error."""
    trains = _planted([0, 0, 0], 15, seed=0)
    for search in (engine.py_spade_detect, spike_stats.spade_detect):
        with pytest.raises(ValueError, match="^cannot count steps of"):
            search(trains, dt=0.0)
    with pytest.raises(ValueError, match="^trains must be contiguous"):
        engine.py_spade_detect([train[::2] for train in trains])
