# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for the rate of refractory violations

"""The rate of refractory violations against intervals counted by hand."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.analysis.spike_stats.sorting_quality import isi_violation_rate


def _train(steps: list[int], size: int = 1000) -> np.ndarray[tuple[int], np.dtype[np.int8]]:
    """Return a train with a spike at each of the steps."""
    train = np.zeros(size, dtype=np.int8)
    train[steps] = 1
    return train


def test_fraction_of_short_intervals() -> None:
    """Of the intervals 1, 1, 38, 1, 149 and 200 ms three are shorter than 1.5 ms."""
    assert isi_violation_rate(_train([10, 11, 12, 50, 51, 200, 400])) == 0.5


@pytest.mark.parametrize("dt", [0.0005, 0.0003, 0.0001, 0.00005])
def test_interval_of_the_refractory_period_is_no_violation(dt: float) -> None:
    """Intervals of exactly 1.5 ms count as allowed at every place in the train."""
    steps = round(0.0015 / dt)
    assert isi_violation_rate(_train(list(range(0, 1000, steps))), dt=dt) == 0.0
    assert isi_violation_rate(_train(list(range(0, 1000, steps - 1))), dt=dt) == 1.0


def test_no_interval() -> None:
    """A train with one spike or none has no violation."""
    assert isi_violation_rate(_train([5])) == 0.0
    assert isi_violation_rate(_train([])) == 0.0


@pytest.mark.parametrize("dt", [0.0, -0.001, float("nan")])
def test_time_step_must_be_positive(dt: float) -> None:
    """A step of no length gives no intervals to compare."""
    with pytest.raises(ValueError, match="dt must be above zero"):
        isi_violation_rate(_train([1, 2]), dt=dt)
