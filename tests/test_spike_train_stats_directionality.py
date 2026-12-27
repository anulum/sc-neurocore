# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the order in which spike trains fire

"""Spike directionality and Spike Train Order against published values and a plain loop.

The trains ``FIRST``, ``SECOND`` and ``THIRD`` and their values are those of the tests of PySpike,
the package of the authors of the method.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sc_neurocore.analysis.spike_stats import spike_directionality, spike_train_order

FIRST = np.array([100.0, 200.0, 300.0])
SECOND = np.array([105.0, 205.0, 300.0])
THIRD = np.array([105.0, 195.0, 500.0])


def _order_by_definition(own: list[float], other: list[float], length: float) -> list[int]:
    """Return the order indicator of equation 7 for each spike of the first train."""

    def shortest(train: list[float], k: int) -> float:
        """Return the shorter of the intervals beside a spike."""
        before = train[k] - train[k - 1] if k > 0 else length
        after = train[k + 1] - train[k] if k + 1 < len(train) else length
        return min(before, after)

    signs = []
    for i, t in enumerate(own):
        j = min(range(len(other)), key=lambda k: abs(other[k] - t))
        window = min(shortest(own, i), shortest(other, j)) / 2
        signs.append(int(abs(other[j] - t) < window) * int(np.sign(other[j] - t)))
    return signs


def test_directionality_has_the_published_values() -> None:
    """Two of three spikes lead, the third pair is simultaneous; one lead and one lag cancel."""
    assert spike_directionality(FIRST, SECOND, 0.0, 1000.0) == pytest.approx(2 / 3)
    assert spike_directionality(SECOND, FIRST, 0.0, 1000.0) == pytest.approx(-2 / 3)
    assert spike_directionality(FIRST, THIRD, 0.0, 1000.0) == 0.0


def test_the_order_of_three_trains_has_the_published_values() -> None:
    """The published sums [[0, 2, 0], [-2, 0, -1], [0, 1, 0]] over trains of three spikes."""
    result = spike_train_order([FIRST, SECOND, THIRD], 0.0, 1000.0)
    wanted = np.array([[0.0, 2.0, 0.0], [-2.0, 0.0, -1.0], [0.0, 1.0, 0.0]]) / 3
    assert result == pytest.approx(wanted)


def test_equal_trains_have_no_order() -> None:
    """A train neither leads nor follows itself."""
    train = np.array([0.1, 0.2, 0.3])
    assert spike_directionality(train, train) == 0.0
    assert spike_train_order([train, train]).tolist() == [[0.0, 0.0], [0.0, 0.0]]


def test_only_coincident_spikes_count() -> None:
    """A gap of 200 ms is no coincidence where the intervals are 100 ms; one of 10 ms is."""
    assert spike_directionality(np.array([0.5]), np.array([0.1, 0.2, 0.7, 0.8])) == 0.0
    assert spike_directionality(np.array([0.5]), np.array([0.6, 0.7])) == 0.0
    assert spike_directionality(np.array([0.5]), np.array([0.51, 0.9])) == 1.0


def test_the_mean_is_over_the_first_train_or_over_both() -> None:
    """One lead of a single spike before one of four: 1 / 1, -1 / 4 and 2 / 5."""
    one, four = np.array([0.5]), np.array([0.2, 0.51, 0.7, 0.9])
    assert spike_directionality(one, four) == pytest.approx(1.0)
    assert spike_directionality(four, one) == pytest.approx(-0.25)
    assert spike_train_order([one, four]) == pytest.approx(np.array([[0.0, 0.4], [-0.4, 0.0]]))


def test_both_follow_the_definition() -> None:
    """Random trains agree with a loop over the spikes and the intervals beside them."""
    rng = np.random.default_rng(59)
    trains = [np.sort(rng.uniform(0.0, 2.0, size)) for size in (25, 40, 40)]
    trains.append(np.sort(trains[1] + rng.normal(0.004, 0.004, 40)))
    order = spike_train_order(trains, -1.0, 3.0)
    for n, first in enumerate(trains):
        for m, second in enumerate(trains):
            signs = _order_by_definition(first.tolist(), second.tolist(), 4.0)
            result = spike_directionality(first, second, -1.0, 3.0)
            assert result == pytest.approx(sum(signs) / first.size)
            assert order[n, m] == pytest.approx(2 * sum(signs) / (first.size + second.size))
    assert order[1, 3] > 0.5


def test_spikes_outside_of_the_recording_do_not_count() -> None:
    """A later pair in the opposite order changes nothing, nor does the order of the times."""
    a, b = np.array([1.52, 0.5]), np.array([1.51, 0.51])
    assert spike_directionality(a, b, 0.0, 1.0) == 1.0
    assert spike_directionality(a, b, 0.0, 2.0) == 0.0


def test_silent_trains_have_no_order() -> None:
    """A train without a spike neither leads nor follows; no trains give an empty matrix."""
    silent, active = np.array([]), np.array([0.1])
    assert spike_directionality(silent, active) == 0.0
    assert spike_directionality(active, silent) == 0.0
    assert spike_directionality(silent, silent) == 0.0
    assert spike_train_order([silent, active]).tolist() == [[0.0, 0.0], [0.0, 0.0]]
    assert spike_train_order([]).shape == (0, 0)


@pytest.mark.parametrize(
    ("times", "t_end", "message"),
    [([0.1], 0.0, "later than t_start"), ([np.nan], 1.0, "must be finite")],
)
def test_the_recording_and_the_times_are_checked(
    times: list[float], t_end: float, message: str
) -> None:
    """A recording without length and times that are no numbers are refused."""
    train: np.ndarray[Any, Any] = np.array(times)
    with pytest.raises(ValueError, match=message):
        spike_directionality(train, np.array([0.1]), 0.0, t_end)
    with pytest.raises(ValueError, match=message):
        spike_train_order([train, train], 0.0, t_end)
