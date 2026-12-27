# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Spike-triggered stimuli, spatial information, place fields, tuning

"""Hold the answers of the stimulus functions against sums worked out by hand and by NumPy.

A place that the animal never visited is no place where the neuron is silent, a step without a
position is left out, and too few spikes give NaN. Before, a neuron that fired evenly had place
fields when part of the track was never visited, one missing position gave no information and no
fields, and the covariance of fewer than three spikes was the identity matrix.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sc_neurocore.analysis.spike_stats import (
    place_field_detection,
    spatial_information,
    spike_triggered_average,
    spike_triggered_covariance,
    tuning_curve,
)

TRAIN = np.array([1, 0, 0, 1, 0, 1, 0, 1], dtype=np.int8)
SQUARES = np.arange(8.0) ** 2
Array = np.ndarray[Any, Any]


def test_the_average_ends_with_the_step_before_the_spike() -> None:
    """The windows of two steps before the spikes at 3, 5 and 7 are averaged, the one at 0 is not."""
    average = spike_triggered_average(SQUARES, TRAIN, window_steps=2)

    np.testing.assert_allclose(average, [(1 + 9 + 25) / 3, (4 + 16 + 36) / 3])


def test_the_average_finds_the_filter_of_a_neuron() -> None:
    """A neuron that fires when a filtered noise is high has an average with the filter's shape."""
    rng = np.random.default_rng(5)
    kernel = np.array([0.0, 1.0, 3.0, 1.0, -2.0])
    noise = rng.normal(size=40_000)
    drive = np.convolve(noise, kernel[::-1])[: noise.size]
    train = np.concatenate([[False], drive[:-1] > 5.0])

    average = spike_triggered_average(noise, train, window_steps=5)

    assert np.corrcoef(average, kernel)[0, 1] > 0.99


@pytest.mark.parametrize("window", [1, 2, 5])
def test_the_covariance_is_that_of_numpy(window: int) -> None:
    """Also a window of one step gives a matrix, with the variance as its only entry."""
    rng = np.random.default_rng(2)
    stimulus, train = rng.normal(size=500), rng.random(500) < 0.2
    rows = [stimulus[step - window : step] for step in np.flatnonzero(train) if step >= window]

    covariance = spike_triggered_covariance(stimulus, train, window)

    assert covariance.shape == (window, window)
    np.testing.assert_allclose(covariance, np.atleast_2d(np.cov(np.transpose(rows))))


def test_too_few_spikes_have_no_average_and_no_covariance() -> None:
    """Without a spike there is no mean, and with a single one no variance."""
    assert np.isnan(spike_triggered_average(SQUARES, np.zeros(8), 3)).tolist() == [True] * 3
    assert np.isnan(spike_triggered_covariance(SQUARES, TRAIN, 6)).all()


@pytest.mark.parametrize("measure", [spike_triggered_average, spike_triggered_covariance])
def test_a_window_without_steps_is_refused(measure: Any) -> None:
    """The refusal names the parameter and its value."""
    with pytest.raises(ValueError, match="window_steps must be at least 1, got 0"):
        measure(SQUARES, TRAIN, 0)


def test_a_stimulus_and_a_train_of_unequal_length_share_their_first_steps() -> None:
    """A spike after the end of the stimulus does not count."""
    longer = np.append(TRAIN, [1, 1])

    np.testing.assert_array_equal(
        spike_triggered_average(SQUARES, longer, 2), spike_triggered_average(SQUARES, TRAIN, 2)
    )


def test_a_spike_in_one_of_four_places_tells_two_bits() -> None:
    """Two bits name one of four equally frequent places; an even rate tells nothing."""
    positions = np.tile(np.arange(4.0), 25)

    assert spatial_information(positions == 1, positions, n_bins=4) == pytest.approx(2.0)
    assert spatial_information(np.ones(100), positions, n_bins=4) == 0.0


def test_information_is_the_sum_of_skaggs() -> None:
    """Rates of 30, 10 and 0 Hz in places visited for 1, 1 and 2 s give the formula's sum."""
    positions = np.repeat([0.0, 1.0, 2.0], [1000, 1000, 2000])
    train = np.zeros(4000)
    train[:30], train[1000:1010] = 1, 1
    share, relative = np.array([0.25, 0.25]), np.array([3.0, 1.0])

    information = spatial_information(train, positions, n_bins=3)

    assert information == pytest.approx(np.sum(share * relative * np.log2(relative)))


def test_a_silent_neuron_tells_nothing_measurable() -> None:
    """Bits per spike have no value without a spike, and without a position."""
    assert np.isnan(spatial_information(np.zeros(20), np.arange(20.0)))
    assert np.isnan(spatial_information(np.ones(3), np.full(3, np.nan)))


def _maze() -> tuple[Array, Array]:
    """Return an even train and the positions of an animal that stays in the ends of a track."""
    rng = np.random.default_rng(1)
    positions = np.concatenate([rng.uniform(0, 1, 1000), rng.uniform(9, 10, 1000)])
    return np.arange(2000) % 10 == 0, positions


def test_places_that_were_never_visited_make_no_fields() -> None:
    """An even neuron has no field, although most of the track was never visited."""
    train, positions = _maze()

    assert place_field_detection(train, positions, n_bins=10, threshold_std=1.0) == []


def test_fields_end_with_the_rate_the_visits_and_the_track() -> None:
    """A lower rate, a bin without a visit and the end of the track each end a field."""
    positions = np.array([0.0, 1.0, 2.0, 3.0, 5.0, 6.0, 7.0, 8.0])
    train = np.array([0, 1, 1, 1, 1, 0, 1, 1])

    fields = place_field_detection(train, positions, n_bins=8, threshold_std=0.5, dt=1.0)

    assert fields == [(1.0, 4.0), (5.0, 6.0), (7.0, 8.0)]


def test_a_neuron_with_a_raised_rate_has_one_field_there() -> None:
    """A rate that is ten times higher between 40 and 60 gives one field from 40 to 60."""
    positions = np.linspace(0, 100, 10_000, endpoint=False)
    period = np.where((positions >= 40) & (positions < 60), 10, 100)
    train = np.arange(10_000) % period == 0

    ((start, end),) = place_field_detection(train, positions, n_bins=10, threshold_std=1.5)

    assert (start, end) == pytest.approx((40.0, 60.0), abs=0.01)


def test_the_tuning_curve_leaves_out_values_that_never_came() -> None:
    """The bins hold the rates of their steps, and NaN where no step falls."""
    train = np.array([1, 1, 0, 1, 0, 0])
    values = np.array([0.0, 0.9, 1.0, 2.0, 9.9, 10.0])

    rates, centres = tuning_curve(train, values, n_bins=5, dt=0.5)

    np.testing.assert_allclose(rates, [4 / 3, 2.0, np.nan, np.nan, 0.0])
    np.testing.assert_allclose(centres, [1.0, 3.0, 5.0, 7.0, 9.0])


def test_large_values_keep_their_last_step() -> None:
    """The highest value belongs to the last bin at any scale, as with a carrier in hertz."""
    values = 1e9 + 1e6 * np.arange(4.0)

    rates, _ = tuning_curve(np.array([0, 0, 0, 1]), values, n_bins=4, dt=1.0)

    assert rates.tolist() == [0.0, 0.0, 0.0, 1.0]


def test_steps_without_a_value_are_left_out() -> None:
    """A gap in the tracking changes nothing but the steps that it hides."""
    train, positions = _maze()
    train = train & (positions < 0.5)
    gaps = np.arange(2000) % 7 == 0
    broken = np.where(gaps, np.nan, positions)

    for measure in (spatial_information, place_field_detection, tuning_curve):
        np.testing.assert_array_equal(
            np.asarray(measure(train, broken, 4)),
            np.asarray(measure(train[~gaps], positions[~gaps], 4)),
        )


def test_one_value_for_all_steps_has_one_rate() -> None:
    """A stimulus that never changes fills the first bin only."""
    rates, centres = tuning_curve(np.array([1, 0]), np.array([7.0, 7.0]), n_bins=2, dt=0.5)

    np.testing.assert_array_equal(rates, [1.0, np.nan])
    assert centres.tolist() == [7.0, 7.0]


def test_no_steps_give_no_bins() -> None:
    """A recording without steps has no rates and no fields."""
    rates, centres = tuning_curve(np.empty(0), np.empty(0))

    assert (rates.size, centres.size) == (0, 0)
    assert place_field_detection(np.empty(0), np.empty(0)) == []


@pytest.mark.parametrize("measure", [spatial_information, place_field_detection, tuning_curve])
@pytest.mark.parametrize(
    ("setting", "message"),
    [
        ({"n_bins": 0}, "n_bins must be at least 1, got 0"),
        ({"dt": 0.0}, "dt must be above 0 and finite, got 0.0"),
        ({"dt": float("nan")}, "dt must be above 0 and finite, got nan"),
        ({"dt": float("inf")}, "dt must be above 0 and finite, got inf"),
    ],
)
def test_no_bins_and_no_step_length_are_refused(
    measure: Any, setting: dict[str, float], message: str
) -> None:
    """The refusal names the parameter and its value."""
    with pytest.raises(ValueError, match=message):
        measure(TRAIN, SQUARES, **setting)
