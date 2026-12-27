# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the detection of rate changes

"""Changes of the firing rate against a published chart, sums by hand and a steady train."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sc_neurocore.analysis.spike_stats import change_point_detection

#: Example of the NIST/SEMATECH e-Handbook, section 6.3.2.3: means of 20 groups with the target 325
#: and the standard deviation 0.635. The sum of the rises exceeds 4.1959 first in group 14, after it
#: left 0 in group 13, and is 3.01, 4.94 and 19.04 in the groups 13, 14 and 20.
NIST_MEANS = [324.925, 324.675, 324.725, 324.35, 325.35, 325.225, 324.125, 324.525, 325.225, 324.6]
NIST_MEANS += [324.625, 325.15, 328.325, 327.25, 327.825, 328.5, 326.675, 327.775, 326.875, 328.35]
#: Nine counts with the mean 200 and the sample standard deviation 127, which is 200 * 0.635.
NIST_BASELINE = [73, 327] * 4 + [200]
#: Nine counts with the mean 5 and the sample standard deviation 1.
STEADY = [4, 6] * 4 + [5]


def _train(counts: list[int], bin_size: int) -> np.ndarray[Any, Any]:
    """Return a train with the given number of spikes in each bin."""
    return np.concatenate([np.arange(bin_size) < count for count in counts]).astype(np.uint8)


def _nist(groups: int, height: float) -> list[int]:
    """Run the published example, with counts of 200 per unit above 324, up to a group."""
    counts = NIST_BASELINE + [round(200 * (mean - 324)) for mean in NIST_MEANS[:groups]]
    found = change_point_detection(
        _train(counts, 1000), bin_size=1000, threshold=height / 0.635, baseline_bins=9
    )
    return [bin_ - 9 + 1 for bin_ in found]


def test_the_published_chart_gives_its_alarm() -> None:
    """Up to group 13 there is no alarm, with group 14 there is one for a rise since group 13."""
    assert _nist(13, 4.1959) == []
    assert _nist(14, 4.1959) == [13]
    assert _nist(20, 4.1959) == [13]


def test_the_sums_of_the_published_chart() -> None:
    """The sum is 3.01 in group 13, below 4.95 in group 14 and between 19.0 and 19.1 at the end."""
    assert (_nist(13, 3.0), _nist(13, 3.02)) == ([13], [])
    assert (_nist(14, 4.93), _nist(14, 4.95)) == ([13], [])
    assert (_nist(20, 19.0), _nist(20, 19.1)) == ([13], [])


@pytest.mark.parametrize("level", [3, 7])
def test_a_shift_of_two_deviations_takes_four_bins(level: int) -> None:
    """Each bin adds 2 - 1/2, so the sum is 4.5 after three bins and exceeds 5 with the fourth."""
    three, four = ([*STEADY, *[level] * bins] for bins in (3, 4))
    assert change_point_detection(_train(three, 10), bin_size=10, baseline_bins=9) == []
    assert change_point_detection(_train(four, 10), bin_size=10, baseline_bins=9) == [9]


def test_the_allowance_holds_small_shifts_back() -> None:
    """A shift of half a deviation adds nothing for 90 bins; without the allowance 11 suffice."""
    train = _train([2 * count for count in STEADY] + [11] * 90, 20)
    assert change_point_detection(train, bin_size=20, baseline_bins=9) == []
    found = change_point_detection(train, bin_size=20, baseline_bins=9, allowance=0.0)
    assert found == [9]


def test_every_change_is_dated_to_its_first_bin() -> None:
    """The rate rises in bin 20 and falls back in bin 60."""
    counts = [4, 6] * 10 + [14, 16] * 20 + [4, 6] * 20
    assert change_point_detection(_train(counts, 20), bin_size=20) == [20, 60]


def test_a_steady_train_has_few_alarms() -> None:
    """200 bins of a steady Poisson train give about one false alarm."""
    rng = np.random.default_rng(71)
    trains = [_train(rng.poisson(5, 200).tolist(), 50) for _ in range(40)]
    alarms = [len(change_point_detection(train)) for train in trains]
    # Simulated mean 0.95 with a standard deviation below 1.1; four standard errors of 40 trains.
    assert np.mean(alarms) < 0.95 + 4 * 1.1 / np.sqrt(40)


def test_after_equal_counts_any_other_count_is_a_change() -> None:
    """Without spread in the baseline there is no doubt; equal counts have no change."""
    regular = [5] * 30
    assert change_point_detection(_train(regular, 10), bin_size=10) == []
    assert change_point_detection(_train([*regular, 6, 5], 10), bin_size=10) == [30]
    assert change_point_detection(_train([*regular, 4, 5], 10), bin_size=10) == [30]


@pytest.mark.parametrize(("bins", "baseline_bins"), [(20, 20), (30, 1), (4, 5)])
def test_a_baseline_needs_two_bins_and_one_after_it(bins: int, baseline_bins: int) -> None:
    """One bin has no spread, and without a bin after the baseline nothing is watched."""
    with pytest.raises(ValueError, match="baseline_bins must be at least 2"):
        change_point_detection(_train([5] * bins, 10), bin_size=10, baseline_bins=baseline_bins)
