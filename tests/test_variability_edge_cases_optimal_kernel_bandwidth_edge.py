# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestOptimalKernelBandwidthEdge from former test_variability_edge_cases.py

"""The bandwidth after Silverman's rule against values by hand."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.analysis.spike_stats.variability import optimal_kernel_bandwidth


def _train(*intervals: int) -> np.ndarray[tuple[int]]:
    """Return a train with these intervals in steps."""
    train = np.zeros(sum(intervals) + 1)
    train[np.cumsum((0, *intervals))] = 1.0
    return train


def test_the_smaller_of_both_spreads_sets_the_bandwidth() -> None:
    """Intervals of 10, 20 and 30 ms have the quartiles 15 and 25 ms and the deviation 8.2 ms."""
    wanted = 0.9 * 0.010 / 1.34 * 3 ** (-1 / 5)
    assert optimal_kernel_bandwidth(_train(10, 20, 30)) == pytest.approx(wanted)


def test_equal_quartiles_leave_the_standard_deviation() -> None:
    """Four intervals of 10 ms and one of 50 ms have the deviation 16 ms."""
    wanted = 0.9 * 0.016 * 5 ** (-1 / 5)
    assert optimal_kernel_bandwidth(_train(10, 10, 10, 10, 50)) == pytest.approx(wanted)


@pytest.mark.parametrize("train", [np.zeros(50), _train(10), _train(*[10] * 200)])
def test_no_bandwidth_without_different_intervals(train: np.ndarray[tuple[int]]) -> None:
    """A silent train, one interval and a long regular train give NaN."""
    assert np.isnan(optimal_kernel_bandwidth(train))
