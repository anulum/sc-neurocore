# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Point-process statistics of single spike trains

"""Conditional intensity, hazard, survivor function and renewal density against their definitions."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from sc_neurocore.analysis.spike_stats import (
    conditional_intensity,
    isi_hazard_function,
    isi_survivor_function,
    renewal_density,
)

#: Rate of the gamma distributions (1/s) and time step (s) of the random renewal trains.
BETA, DT = 50.0, 1e-4


def train_of(intervals: list[int] | np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """Return a train that starts and ends with a spike and has these intervals in steps."""
    times = np.concatenate([[0], np.cumsum(intervals)])
    train = np.zeros(times[-1] + 1, dtype=np.int8)
    train[times] = 1
    return train


def renewal_train(shape: int) -> np.ndarray[Any, Any]:
    """Return a train of 3000 independent gamma intervals, each rounded up to whole steps."""
    intervals = np.random.default_rng(shape).gamma(shape, 1 / BETA, size=3000)
    return train_of(np.ceil(intervals / DT).astype(int))


@pytest.mark.parametrize("steps", [0, 1, 30, 49, 50, 51, 200])
def test_a_steady_train_has_a_steady_intensity(steps: int) -> None:
    """The start counts the part of the window in the train; before the first step is nothing."""
    intensity = conditional_intensity(np.ones(steps, dtype=np.int8), window_ms=50.0)
    assert intensity == pytest.approx(np.array([np.nan] + [1000.0] * 200)[:steps], nan_ok=True)


@pytest.mark.parametrize("window", [1, 4, 5])
def test_the_intensity_counts_the_spikes_before_the_step(window: int) -> None:
    """Each value is the number of spikes in the window before the step over its time."""
    train = np.random.default_rng(5).integers(0, 2, 40)
    intensity = conditional_intensity(train, dt=0.001, window_ms=window)
    before = [train[max(i - window, 0) : i] for i in range(1, 40)]
    assert intensity[1:] == pytest.approx([part.mean() / 0.001 for part in before])


def test_the_intensity_does_not_know_the_future() -> None:
    """A spike raises the intensity in the steps after it and in no other."""
    train = np.zeros(30, dtype=np.int8)
    train[10] = 1
    intensity = conditional_intensity(train, dt=0.001, window_ms=4.0)
    assert np.flatnonzero(intensity > 0).tolist() == [11, 12, 13, 14]
    assert intensity[11:15] == pytest.approx([250.0] * 4)


@pytest.mark.parametrize(
    ("bins", "hazard", "centers"),
    [
        (6, [1 / 6, 1 / 5, 1 / 4, 1 / 3, 1 / 2, 1], [1, 2, 3, 4, 5, 6]),
        (3, [2 / 6 / 2, 2 / 4 / 2, 2 / 2 / 2], [1.5, 3.5, 5.5]),
        (4, [2 / 6 / 2, 2 / 4 / 2, 2 / 2 / 2], [1.5, 3.5, 5.5]),
    ],
)
def test_the_hazard_of_six_intervals(bins: int, hazard: list[float], centers: list[float]) -> None:
    """Of the intervals 1 to 6 ms one in six ends after 1 ms, one in five of the rest after 2."""
    values, times = isi_hazard_function(train_of([4, 1, 6, 3, 2, 5]), dt=0.001, bins=bins)
    assert values == pytest.approx(np.array(hazard) / 0.001)
    assert times == pytest.approx(np.array(centers) * 0.001)


@pytest.mark.parametrize(
    ("shape", "survivor"),
    [(1, lambda t: np.exp(-BETA * t)), (2, lambda t: (1 + BETA * t) * np.exp(-BETA * t))],
)
def test_the_hazard_of_gamma_intervals(
    shape: int, survivor: Callable[[np.ndarray[Any, Any]], np.ndarray[Any, Any]]
) -> None:
    """The share of intervals that end in a bin follows from the survivor function at its edges."""
    values, times = isi_hazard_function(renewal_train(shape), dt=DT, bins=30)
    width = times[1] - times[0]
    # An interval of n steps was drawn between n - 1 and n, so the bin starts half a step earlier.
    start = times - DT / 2 - width / 2
    share = 1 - survivor(start + width) / survivor(start)
    reaching = 3000 * survivor(start)
    many = reaching >= 50
    # Five standard deviations of a binomial share.
    error = 5 * np.sqrt(share * (1 - share) / reaching)
    assert np.count_nonzero(many) >= 10
    assert np.all(np.abs(values * width - share)[many] <= error[many])


def test_a_regular_train_has_all_its_hazard_at_one_time() -> None:
    """Every interval of 25 ms ends in the step after 25 ms: the hazard is 1 per step."""
    values, times = isi_hazard_function(train_of([25] * 40), dt=0.001)
    assert values == pytest.approx([1000.0])
    assert times == pytest.approx([0.025])


def test_the_survivor_function_of_four_intervals() -> None:
    """Of the intervals 1 to 4 ms all exceed 0.5 ms and a quarter exceeds 3.5 ms."""
    values, times = isi_survivor_function(train_of([3, 1, 4, 2]), dt=0.001, bins=4)
    assert values == pytest.approx([1.0, 0.75, 0.5, 0.25])
    assert times == pytest.approx([0.0005, 0.0015, 0.0025, 0.0035])


@pytest.mark.parametrize("bins", [30, 4])
def test_the_renewal_density_counts_every_later_spike(bins: int) -> None:
    """Each value is the share of pairs of steps at these lags that start and end with a spike."""
    train = np.random.default_rng(11).integers(0, 4, 80) == 0
    intervals = np.diff(np.flatnonzero(train))
    longest = int(intervals.max())
    width = int(np.ceil(longest / bins))
    expected, centers = [], []
    for start in range(1, longest + 1, width):
        lags = range(start, min(start + width, longest + 1))
        ends = [train[i + lag] for lag in lags for i in range(80 - lag) if train[i]]
        expected.append(np.mean(ends) * intervals.mean())
        centers.append(np.mean(lags) * 0.002)
    values, times = renewal_density(train, dt=0.002, bins=bins)
    assert values == pytest.approx(expected)
    assert times == pytest.approx(centers)


@pytest.mark.parametrize("shape", [1, 2])
def test_the_renewal_density_of_gamma_intervals(shape: int) -> None:
    """It is 1 for a Poisson train and 1 - exp(-2 beta t) for a gamma distribution of shape 2."""
    train = renewal_train(shape)
    values, times = renewal_density(train, dt=DT, bins=30)
    width = times[1] - times[0]
    # The mean of the density over the bin; the last bin can be narrower and is left out.
    fall = 0.0 if shape == 1 else np.sinh(BETA * width) / (BETA * width)
    expected = 1 - fall * np.exp(-2 * BETA * times)
    # Five standard deviations of a Poisson count of pairs, with spikes at the rate beta / shape.
    pairs = 3000 * BETA / shape * width * expected
    assert np.all(np.abs(values / expected - 1)[:-1] <= 5 / np.sqrt(pairs[:-1]))


def test_the_renewal_density_of_a_regular_train() -> None:
    """The next spike follows after 25 ms with the density 1 per step, 25 times the mean rate."""
    values, times = renewal_density(train_of([25] * 40), dt=0.001)
    assert values == pytest.approx([0.0] * 24 + [25.0])
    assert times == pytest.approx(np.arange(1, 26) * 0.001)


@pytest.mark.parametrize("function", [isi_hazard_function, renewal_density])
def test_four_intervals_are_too_few(
    function: Callable[..., tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]],
) -> None:
    """Four intervals give two empty arrays and five give values."""
    assert [part.size for part in function(train_of([1, 2, 3, 4]))] == [0, 0]
    assert all(part.size == 5 for part in function(train_of([1, 2, 3, 4, 5])))


@pytest.mark.parametrize("function", [isi_hazard_function, renewal_density])
@pytest.mark.parametrize(("dt", "bins"), [(0.0, 30), (-0.001, 30), (float("nan"), 30), (0.001, 0)])
def test_a_useless_step_or_number_of_bins_is_refused(
    function: Callable[..., tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]],
    dt: float,
    bins: int,
) -> None:
    """A time step that is not above zero and less than one bin have no result."""
    with pytest.raises(ValueError, match="^dt must be above 0 and bins at least 1"):
        function(train_of([1, 2, 3, 4, 5]), dt=dt, bins=bins)
