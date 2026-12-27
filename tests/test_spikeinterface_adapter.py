# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for recorded spikes as bitstreams, currents and probabilities

"""Recorded spike times as bitstreams, currents and probabilities."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from sc_neurocore.adapters.spikeinterface import (
    firing_rates_to_sc_probs,
    from_sorting,
    spike_trains_to_bitstreams,
    spike_trains_to_population_input,
)

_TIMES = {4: np.array([0.0, 2.5, 2.9, 7.0]), 1: np.array([5.0]), 2: np.array([])}


def _ones(matrix: npt.NDArray[Any]) -> list[list[int]]:
    """Return the bins with a spike of each unit."""
    return [np.flatnonzero(row).tolist() for row in matrix]


def test_a_spike_stands_in_the_bin_that_holds_its_time() -> None:
    """Units in ascending order; two spikes in one bin are one."""
    matrix = spike_trains_to_bitstreams(_TIMES, duration_ms=8.0)
    assert matrix.shape == (3, 8)
    assert matrix.dtype == np.uint8
    assert _ones(matrix) == [[5], [], [0, 2, 7]]


def test_the_last_bin_is_shorter_when_the_width_does_not_fit() -> None:
    """Eight milliseconds hold two bins of three and one of two."""
    assert _ones(spike_trains_to_bitstreams(_TIMES, duration_ms=8.0, dt=3.0)) == [[1], [], [0, 2]]


def test_spikes_outside_the_time_are_left_out() -> None:
    """Neither the first nor the last bin gets what lies before the start or after the end."""
    times = {0: np.array([-3.0, 4.0, 10.0, 500.0]), 1: np.array([9.999])}
    assert _ones(spike_trains_to_bitstreams(times, duration_ms=10.0)) == [[4], [9]]
    assert spike_trains_to_population_input(times, 10.0).sum(axis=0).tolist() == [1.0, 1.0]
    probabilities = firing_rates_to_sc_probs(times, duration_ms=10.0, max_rate_hz=200.0)
    assert probabilities.tolist() == [0.5, 0.5]


@pytest.mark.parametrize("dt", [0.1, 0.025, 0.05, 0.7, 1 / 3])
def test_a_multiple_of_the_width_begins_a_new_bin(dt: float) -> None:
    """Every bin gets its own spike, although 0.3 / 0.1 is below 3 and 1.1 / 0.1 above 11."""
    for bins in (3, 11, 1000):
        times = {0: np.arange(bins) * dt}
        assert spike_trains_to_bitstreams(times, bins * dt, dt).tolist() == [[1] * bins]


def test_a_time_just_before_the_end_stays_in_the_last_bin() -> None:
    """It lies within the tolerance of the end, but it is still before it."""
    times = {0: np.array([np.nextafter(3.0, 0.0)])}
    assert _ones(spike_trains_to_bitstreams(times, duration_ms=3.0)) == [[2]]


def test_a_recording_shorter_than_a_bin_has_one() -> None:
    """The bin is as short as the recording."""
    assert spike_trains_to_bitstreams({0: np.array([0.1])}, 0.2, dt=1.0).tolist() == [[1]]


def test_currents_are_the_bitstreams_turned_round() -> None:
    """One column for each unit, as floating-point numbers."""
    currents = spike_trains_to_population_input(_TIMES, duration_ms=8.0)
    assert currents.dtype == np.float64
    assert np.array_equal(currents, spike_trains_to_bitstreams(_TIMES, duration_ms=8.0).T)


def test_a_rate_becomes_its_share_of_the_largest_one() -> None:
    """50 and 200 spikes in a second with a largest rate of 100 Hz."""
    times = {0: np.arange(0.0, 1000.0, 20.0), 1: np.arange(0.0, 1000.0, 5.0), 2: np.array([])}
    assert firing_rates_to_sc_probs(times, duration_ms=1000.0).tolist() == [0.5, 1.0, 0.0]


class _Samples:
    """A sorting with the four methods that are asked, at 30,000 samples per second."""

    def __init__(self, spikes: dict[str, list[int]], samples: int) -> None:
        self.spikes = spikes
        self.samples = samples

    def get_unit_ids(self) -> list[str]:
        """Return the names of the units."""
        return list(self.spikes)

    def get_sampling_frequency(self) -> float:
        """Return the samples of a second."""
        return 30_000.0

    def get_total_samples(self) -> int:
        """Return the length of the recording."""
        return self.samples

    def get_unit_spike_train(self, unit: str) -> npt.NDArray[np.int64]:
        """Return the samples of the spikes of a unit."""
        return np.array(self.spikes[unit], dtype=np.int64)


def test_a_sorting_gives_its_samples_as_bins() -> None:
    """30 samples are a millisecond; the order of the units is that of their numbers."""
    sorting = _Samples({"10": [29, 30, 59, 60], "2": [299], "3": []}, samples=300)
    assert _ones(from_sorting(sorting)) == [[9], [], [0, 1, 2]]


def test_every_tenth_of_a_millisecond_of_a_sorting_has_its_own_bin() -> None:
    """Three samples are 0.1 ms, a number that floating point does not hold."""
    sorting = _Samples({"0": list(range(0, 3000, 3))}, samples=3000)
    assert from_sorting(sorting, dt=0.1).tolist() == [[1] * 1000]


_Convert = Callable[[dict[int, npt.NDArray[np.float64]], float, float], npt.NDArray[Any]]


@pytest.mark.parametrize(
    "convert",
    [spike_trains_to_bitstreams, spike_trains_to_population_input, firing_rates_to_sc_probs],
)
def test_times_and_widths_that_mean_nothing_are_refused(convert: _Convert) -> None:
    """A duration, a width or a rate of 0, below it or without end, and a time that is no number."""
    for value in (0.0, -1.0, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="duration_ms must be positive"):
            convert({0: np.array([1.0])}, value, 1.0)
        with pytest.raises(ValueError, match="(dt|max_rate_hz) must be positive"):
            convert({0: np.array([1.0])}, 10.0, value)
    with pytest.raises(ValueError, match="unit 7 has a spike time that is not finite"):
        convert({7: np.array([1.0, float("nan")])}, 10.0, 1.0)
