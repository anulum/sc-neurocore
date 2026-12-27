# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestISIEntropy from former test_spike_train_stats.py

"""The entropy of the inter-spike intervals against counts by hand."""

from __future__ import annotations

import math

import numpy as np
import pytest

from sc_neurocore.analysis.spike_stats import isi_entropy


def _train(intervals: list[int]) -> np.ndarray[tuple[int]]:
    """Return a train with these intervals in steps."""
    train = np.zeros(sum(intervals) + 1)
    train[np.cumsum([0, *intervals])] = 1.0
    return train


def test_three_equally_frequent_intervals() -> None:
    """Intervals of 10, 20 and 30 steps, each in a third of the cases, have log2(3) bits.

    The interval of 20 steps lies on the edge between two bins, and it stays in one of them.
    """
    assert isi_entropy(_train([10, 20, 30] * 40)) == pytest.approx(math.log2(3))


def test_intervals_spread_evenly_have_the_largest_entropy() -> None:
    """Each length from 1 to 20 steps once fills all 20 bins alike; random intervals do not."""
    assert isi_entropy(_train(list(range(1, 21)))) == pytest.approx(math.log2(20))
    poisson = (np.random.default_rng(42).random(20_000) < 0.05).astype(np.int8)
    assert 2.0 < isi_entropy(poisson) < 0.8 * math.log2(20)


def test_the_length_of_a_step_changes_nothing() -> None:
    """The bins follow the range of the intervals in every unit."""
    train = (np.random.default_rng(1).random(2000) < 0.05).astype(np.int8)
    assert isi_entropy(train, dt=0.0007) == isi_entropy(train)


def test_the_number_of_bins_limits_the_entropy() -> None:
    """The intervals 1 to 20 in four bins have 2 bits; no bin at all is refused."""
    train = _train(list(range(1, 21)))
    assert isi_entropy(train, bins=4) == pytest.approx(2.0)
    with pytest.raises(ValueError, match="bins"):
        isi_entropy(train, bins=0)
