# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestOptimalBinWidthEdge from former test_variability_edge_cases.py

"""The optimal bin width against a plain loop and the theory for a rate that is known."""

from __future__ import annotations

import math
from statistics import fmean, pvariance

import numpy as np
import pytest

from sc_neurocore.analysis.spike_stats.variability import optimal_bin_width


def _best_width(spikes: list[int], steps: int) -> int:
    """Return the width in steps that algorithm 1 of the paper finds with a plain loop."""
    costs: dict[int, float] = {}
    for bins in range(2, steps + 1):
        width = steps // bins
        counts = [0] * (steps // width)
        for spike in spikes:
            if spike // width < len(counts):
                counts[spike // width] += 1
        costs[width] = (2 * fmean(counts) - pvariance(counts)) / width**2
    return min(costs, key=lambda width: costs[width])


def test_only_bins_inside_the_recording_count() -> None:
    """One spike per second for 10 s: two bins of 5 s have the lowest cost, (2 5 - 0) / 25 = 0.4."""
    train = np.zeros(10_000)
    train[::1000] = 1.0
    assert optimal_bin_width(train) == pytest.approx(5.0)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_the_width_is_the_one_of_algorithm_1(seed: int) -> None:
    """Trains of 997 steps with bursts agree with the algorithm in a plain loop."""
    steps = np.arange(997)
    share = np.where(steps % 199 < 40, 0.3, 0.02)
    train = (np.random.default_rng(seed).random(997) < share).astype(np.int8)
    wanted = _best_width(np.flatnonzero(train).tolist(), 997)
    assert wanted < 199
    assert optimal_bin_width(train, dt=0.002) == pytest.approx(wanted * 0.002)


def test_the_width_for_a_sinusoidal_rate_is_near_the_theoretical_optimum() -> None:
    """The error of the histogram exceeds the least possible one by less than a tenth.

    For the rate 100 (1 + sin(2 pi t)) Hz equation 2.22 of the paper gives the mean squared error of
    a histogram with the width w: 100 / w + 5000 (1 - 2 (1 - cos(2 pi w)) / (2 pi w)^2).
    """

    def error(width: float) -> float:
        """Return the mean squared error of the histogram in Hz squared."""
        x = 2 * math.pi * width
        return 100 / width + 5000 * (1 - 2 * (1 - math.cos(x)) / x**2)

    dt = 0.0002
    time = np.arange(0, 60, dt)
    share = 100 * (1 + np.sin(2 * np.pi * time)) * dt
    train = np.random.default_rng(11).random(time.size) < share
    least = min(error(step / 1000) for step in range(10, 1000))
    assert error(optimal_bin_width(train, dt)) < 1.1 * least


def test_a_width_needs_two_spikes() -> None:
    """A silent train and a single spike have no best width."""
    train = np.zeros(50)
    assert np.isnan(optimal_bin_width(train))
    train[25] = 1.0
    assert np.isnan(optimal_bin_width(train))
