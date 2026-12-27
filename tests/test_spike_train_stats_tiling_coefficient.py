# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the spike time tiling coefficient

"""The spike time tiling coefficient against published values and a plain loop.

The trains ``FIRST`` and ``SECOND`` and the value of their coefficient, "obtained with pencil and
paper according to original paper", come from the tests of the package Elephant, and so does the
example with windows over the whole recording.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sc_neurocore.analysis.spike_stats import spike_time_tiling_coefficient

#: Spike times in ms, all below 50 ms.
FIRST = [1.3, 7.56, 15.87, 28.23, 30.9, 34.2, 38.2, 43.2]
SECOND = [1.02, 2.71, 18.82, 28.46, 28.79, 43.6]


def _train(spikes: list[int], steps: int) -> np.ndarray[Any, Any]:
    """Return a train with a spike at each of the steps."""
    train = np.zeros(steps, dtype=np.uint8)
    train[spikes] = 1
    return train


def _by_definition(x: np.ndarray[Any, Any], y: np.ndarray[Any, Any], delta: int) -> float:
    """Count spikes and steps inside the windows one by one."""

    def term(own: list[int], other: list[int]) -> float:
        near = sum(any(abs(i - j) <= delta for j in other) for i in own) / len(own)
        # The step from t to t + 1 lies in a window if both of its ends do.
        tiled = sum(
            any(j - delta <= t and t + 1 <= j + delta for j in other) for t in range(x.size)
        )
        return (near - tiled / x.size) / (1 - near * tiled / x.size)

    a, b = (np.flatnonzero(train).tolist() for train in (x, y))
    return (term(a, b) + term(b, a)) / 2


def test_it_has_the_published_value() -> None:
    """The example of Elephant on steps of 0.01 ms, in both orders."""
    a, b = (_train([round(100 * t) for t in times], 5000) for times in (FIRST, SECOND))
    wanted = pytest.approx(0.495860165593, abs=1e-12)
    assert spike_time_tiling_coefficient(a, b, dt_param=1e-5, delta_ms=5.0) == wanted
    assert spike_time_tiling_coefficient(b, a, dt_param=1e-5, delta_ms=5.0) == wanted


def test_windows_over_the_whole_recording_count_one() -> None:
    """Where T is 1 every spike is inside and the term is 1: the examples give 1/3 and 1."""
    three, one = _train([1, 5, 9], 10), _train([5], 10)
    assert spike_time_tiling_coefficient(three, one, delta_ms=3.0) == pytest.approx(1 / 3)
    assert spike_time_tiling_coefficient(one, three, delta_ms=3.0) == pytest.approx(1 / 3)
    assert spike_time_tiling_coefficient(three, one, delta_ms=5000.0) == 1.0


def test_the_last_step_of_the_window_counts_at_every_time() -> None:
    """Spikes 5 ms apart are inside of 5 ms wherever they are; 6 ms apart they give -T."""
    trains = [_train([k], 1000) for k in range(10, 710)]
    near = [spike_time_tiling_coefficient(a, b) for a, b in zip(trains[:-5], trains[5:])]
    far = [spike_time_tiling_coefficient(a, b) for a, b in zip(trains[:-6], trains[6:])]
    assert near == pytest.approx([1.0] * 695)
    assert far == pytest.approx([-0.01] * 694)


@pytest.mark.parametrize("delta", [1, 2, 5, 9])
def test_it_follows_the_definition(delta: int) -> None:
    """Random trains agree with a count of the spikes and steps inside the windows."""
    rng = np.random.default_rng(37)
    a, b = (rng.random((2, 300)) < np.array([[0.04], [0.09]])).astype(np.uint8)
    result = spike_time_tiling_coefficient(a, b, delta_ms=float(delta))
    assert result == pytest.approx(_by_definition(a, b, delta))


def test_a_silent_train_gives_zero() -> None:
    """The coefficient is not defined without spikes and is reported as 0."""
    silent, active = _train([], 200), _train([20, 40], 200)
    assert spike_time_tiling_coefficient(silent, active) == 0.0
    assert spike_time_tiling_coefficient(active, silent) == 0.0


@pytest.mark.parametrize(("dt", "delta_ms"), [(0.0, 5.0), (0.001, -1.0)])
def test_a_window_needs_steps_and_a_length(dt: float, delta_ms: float) -> None:
    """A step of no length and a negative window are refused."""
    with pytest.raises(ValueError, match="cannot count steps"):
        spike_time_tiling_coefficient(_train([5], 9), _train([5], 9), dt, delta_ms)
