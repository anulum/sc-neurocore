# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestSampleEntropyEdge from former test_variability_edge_cases.py

"""The sample entropy against counts by hand, a plain loop and random trains with a known value."""

from __future__ import annotations

import math

import numpy as np
import pytest

from sc_neurocore.analysis.spike_stats.variability import sample_entropy


def _pairs(x: list[float], length: int, r: float, stretches: int) -> int:
    """Count the pairs of the first stretches that differ by at most r in each of their steps."""
    return sum(
        all(abs(x[i + k] - x[j + k]) <= r for k in range(length))
        for i in range(stretches)
        for j in range(i + 1, stretches)
    )


@pytest.mark.parametrize("length", [6, 20])
def test_an_alternating_series_has_no_entropy(length: int) -> None:
    """In 0 1 0 1 0 1 both pairs of equal stretches go on alike, so the entropy is 0."""
    assert sample_entropy(np.tile([0, 1], length // 2)) == 0.0


def test_both_lengths_count_the_same_stretches() -> None:
    """In 0 0 0 1 0 0 four zeros have a next step: 6 pairs, 3 of them with an equal one."""
    assert sample_entropy(np.array([0, 0, 0, 1, 0, 0]), m=1) == pytest.approx(math.log(2))


@pytest.mark.parametrize(("m", "r_factor"), [(0, 0.2), (1, 0.5), (2, 0.2), (3, 1.0)])
def test_random_numbers_follow_the_plain_loop(m: int, r_factor: float) -> None:
    """Normal numbers agree with the two counts written out from the definition."""
    x = np.random.default_rng(14).normal(size=120)
    r = r_factor * float(np.std(x))
    a, b = (_pairs(x.tolist(), length, r, 120 - m) for length in (m + 1, m))
    assert a > 0
    assert sample_entropy(x, m=m, r_factor=r_factor) == pytest.approx(-math.log(a / b))


def test_independent_spikes_have_the_entropy_of_one_step() -> None:
    """With a spike in 30 % of the steps two steps agree with 0.3^2 + 0.7^2 = 0.58."""
    train = (np.random.default_rng(15).random(2000) < 0.3).astype(np.int8)
    # Four standard errors: a step agrees with a share 0.3 or 0.7 of the others, variance 0.0336,
    # and each of the 2000 steps stands on both sides of a pair.
    tolerance = 4 * 2 * math.sqrt(0.0336 / 2000) / 0.58
    assert sample_entropy(train) == pytest.approx(-math.log(0.58), abs=tolerance)


def test_a_match_that_never_lasts_is_infinite() -> None:
    """In 0 0 1 0 0 0 the stretch 0 0 comes twice and goes on with 1 and with 0."""
    assert sample_entropy(np.array([0, 0, 1, 0, 0, 0])) == math.inf


def test_without_a_match_there_is_no_value() -> None:
    """A ramp never repeats, and three steps hold only one stretch of two with a next step."""
    assert math.isnan(sample_entropy(np.arange(10.0)))
    assert math.isnan(sample_entropy(np.zeros(3)))
    assert sample_entropy(np.zeros(4)) == 0.0


@pytest.mark.parametrize(("m", "r_factor"), [(-1, 0.2), (2, -0.1)])
def test_negative_parameters_are_refused(m: int, r_factor: float) -> None:
    """A length and a tolerance cannot be negative."""
    with pytest.raises(ValueError, match="must not be negative"):
        sample_entropy(np.zeros(20), m=m, r_factor=r_factor)
