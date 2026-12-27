# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestInformationTheory from former test_spike_train_stats_extended.py

"""Information measures of spike trains against closed solutions, values by hand and plain loops."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Hashable, Iterable, Sequence

import numpy as np
import pytest
from scipy.special import digamma
from scipy.stats import kstest

from sc_neurocore.analysis.spike_stats import (
    kozachenko_leonenko_mi,
    noise_entropy,
    spike_train_entropy,
    stimulus_specific_information,
    time_rescaling_ks_test,
)


def _bits(outcomes: Iterable[Hashable]) -> float:
    """Return the entropy of a list of outcomes as the formula has it."""
    counts = Counter(outcomes)
    total = sum(counts.values())
    return -sum(c / total * math.log2(c / total) for c in counts.values())


def _neighbour_estimate(x: Sequence[float], y: Sequence[float], k: int) -> float:
    """Return equation 8 of Kraskov et al. (2004) with a plain loop over the points."""
    n = len(x)
    mean = 0.0
    for i in range(n):
        others = [j for j in range(n) if j != i]
        distances = sorted(max(abs(x[i] - x[j]), abs(y[i] - y[j])) for j in others)
        n_x = sum(abs(x[i] - x[j]) < distances[k - 1] for j in others)
        n_y = sum(abs(y[i] - y[j]) < distances[k - 1] for j in others)
        mean += float(digamma(n_x + 1) + digamma(n_y + 1)) / n
    return float(digamma(k) + digamma(n)) - mean


def test_every_word_once_has_the_entropy_of_its_length() -> None:
    """In the De Bruijn sequence 0001011100 each word of three bins comes once: 3 bits."""
    train = np.array([0, 0, 0, 1, 0, 1, 1, 1, 0, 0])
    assert spike_train_entropy(train, bin_size=1, word_length=3) == pytest.approx(3.0)
    # With bins of two steps the train is 0 1 1 1 0, and two of its four words are equal.
    assert spike_train_entropy(train, bin_size=2, word_length=2) == pytest.approx(1.5)


def test_words_of_64_bins_are_told_apart() -> None:
    """The longest words count: 65 bins with one spike at the start hold two different words."""
    train = np.zeros(65)
    train[0] = 1.0
    assert spike_train_entropy(train, bin_size=1, word_length=64) == pytest.approx(1.0)


def test_equal_repeats_have_no_noise_entropy() -> None:
    """Repeats that agree at each time leave 0 bits, although their words vary over time."""
    train = np.tile([1, 0, 0, 1, 1, 0, 1, 0], 6)
    assert noise_entropy(train, n_trials=6, bin_size=1, word_length=2) == 0.0
    assert spike_train_entropy(train, bin_size=1, word_length=2) > 1.0


def test_noise_entropy_is_the_mean_over_the_times_in_a_repeat() -> None:
    """Of two repeats 10 and 11 the first bins agree (0 bits) and the second do not (1 bit)."""
    train = np.array([1, 0, 1, 1])
    assert noise_entropy(train, n_trials=2, bin_size=1, word_length=1) == pytest.approx(0.5)


def test_noise_entropy_follows_equation_9_of_strong_et_al() -> None:
    """A random train agrees with a plain loop over the times and the repeats."""
    train = (np.random.default_rng(4).random(607) < 0.15).astype(np.int8)
    # Six repeats of 101 steps in bins of five steps: one step of each repeat is left over.
    repeats = [train[101 * r : 101 * r + 100].tolist() for r in range(6)]
    bins = [[int(any(repeat[b : b + 5])) for b in range(0, 100, 5)] for repeat in repeats]
    at_each_time = [_bits(tuple(b[t : t + 3]) for b in bins) for t in range(18)]
    assert noise_entropy(train, n_trials=6, bin_size=5, word_length=3) == pytest.approx(
        sum(at_each_time) / 18
    )


def test_a_count_that_names_the_stimulus_carries_all_its_information() -> None:
    """Two stimuli with counts of their own have 1 bit each, whatever the counts are."""
    information = stimulus_specific_information(np.array([1, 3, 1, 3]), np.array([0, 1, 0, 1]))
    np.testing.assert_allclose(information, [1.0, 1.0])


def test_stimulus_specific_information_by_hand() -> None:
    """The stimulus with a count of its own in half of its trials has more than the other.

    Count 0 leaves H(1/3) = 0.918296 bits of the 1 bit and count 2 leaves none, so the values are
    0.081704 for the stimulus that always gives 0, and the mean of 0.081704 and 1 for the other.
    The first value belongs to the smaller label.
    """
    information = stimulus_specific_information(np.array([0, 2, 0, 0]), np.array([3, 3, 7, 7]))
    np.testing.assert_allclose(information, [0.540852, 0.081704], atol=1e-6)


def test_stimulus_specific_information_adds_up_to_the_mutual_information() -> None:
    """Weighted with the share of each stimulus the values give H(S) + H(R) - H(S, R)."""
    rng = np.random.default_rng(5)
    stimuli = rng.integers(0, 4, 300)
    counts = rng.poisson(1 + 2 * stimuli)
    pairs = list(zip(stimuli.tolist(), counts.tolist(), strict=True))
    wanted = _bits(stimuli.tolist()) + _bits(counts.tolist()) - _bits(pairs)
    shares = np.bincount(stimuli) / stimuli.size
    assert shares @ stimulus_specific_information(counts, stimuli) == pytest.approx(wanted)


@pytest.mark.parametrize("k", [1, 3, 6])
def test_the_neighbour_estimate_follows_equation_8(k: int) -> None:
    """Dependent samples agree with the equation in a plain loop."""
    rng = np.random.default_rng(6)
    x = rng.normal(size=80)
    y = x + rng.normal(0.0, 0.5, size=80)
    wanted = _neighbour_estimate(x.tolist(), y.tolist(), k)
    assert wanted > 0.0
    assert kozachenko_leonenko_mi(x, y, k=k) == pytest.approx(wanted, rel=1e-12)


@pytest.mark.parametrize("correlation", [0.0, 0.6, 0.9])
def test_the_neighbour_estimate_of_gaussian_variables(correlation: float) -> None:
    """Gaussian variables have the information -ln(1 - r^2) / 2."""
    rng = np.random.default_rng(7)
    x, other = rng.normal(size=(2, 2000))
    y = correlation * x + math.sqrt(1 - correlation**2) * other
    # Four standard errors: the log density ratio has the variance r^2, the k-th neighbour adds
    # psi'(3) = 0.39.
    tolerance = 4 * math.sqrt((correlation**2 + 0.39) / 2000)
    wanted = -0.5 * math.log(1 - correlation**2)
    assert kozachenko_leonenko_mi(x, y) == pytest.approx(wanted, abs=tolerance)


def test_the_neighbour_estimate_of_values_that_repeat() -> None:
    """Two fair bits that agree in 3 of 4 cases share ln(2) - H(1/4) = 0.1308 nats."""
    rng = np.random.default_rng(8)
    x = rng.integers(0, 2, 2000)
    y = np.where(rng.random(2000) < 0.75, x, 1 - x)
    wanted = math.log(2) + 0.75 * math.log(0.75) + 0.25 * math.log(0.25)
    # Four standard errors: the log ratio ln(1.5) or ln(0.5) has the variance 0.23, psi'(3) 0.39.
    tolerance = 4 * math.sqrt((0.23 + 0.39) / 2000)
    assert kozachenko_leonenko_mi(x, y) == pytest.approx(wanted, abs=tolerance)
    assert kozachenko_leonenko_mi(x, x) == pytest.approx(math.log(2), abs=tolerance)


def test_constant_samples_share_nothing() -> None:
    """Samples without any variation give an estimate near zero and not infinity."""
    # Four standard errors of independent samples, psi'(3) = 0.39 for each.
    tolerance = 4 * math.sqrt(0.39 / 400)
    assert kozachenko_leonenko_mi(np.zeros(400), np.zeros(400)) == pytest.approx(0, abs=tolerance)


@pytest.mark.parametrize("z", [[0.3, 0.4, 0.5, 0.6, 0.9], [0.3, 0.45, 0.6, 0.8, 0.97]])
def test_the_ks_statistic_looks_at_both_sides_of_a_step(z: list[float]) -> None:
    """Before the first value the uniform distribution is already 0.3 above the steps."""
    times = np.cumsum(-np.log1p(-np.array(z)))
    statistic, passes = time_rescaling_ks_test(times, lambda t: 1.0, 0.0, 20.0)
    assert statistic == pytest.approx(0.3)
    assert passes is True


def test_the_ks_statistic_of_a_rate_that_changes() -> None:
    """For a rate 20 + 60 t the integrals are known, and SciPy gives the statistic of the z."""
    times = np.sort(np.random.default_rng(9).uniform(0, 2, 120))
    integral = 20 * times + 30 * times**2
    z = 1 - np.exp(-np.diff(integral, prepend=0.0))
    statistic, _ = time_rescaling_ks_test(times[::-1], lambda t: 20 + 60 * t, 0.0, 2.0)
    # The rate is a straight line, so the trapezoidal rule has no error.
    assert statistic == pytest.approx(kstest(z, "uniform").statistic)


def test_a_right_rate_fails_in_about_one_case_of_twenty() -> None:
    """Poisson trains with their own rate fail seldom, and always with a third of it."""
    rng = np.random.default_rng(10)
    trains = [np.cumsum(rng.exponential(1 / 50, 100)) for _ in range(300)]
    right = [time_rescaling_ks_test(t, lambda s: 50.0, 0.0, 9.0)[1] for t in trains]
    # Four standard deviations of the number of failures around 5 % of 300.
    assert abs(right.count(False) - 15) <= 4 * math.sqrt(300 * 0.05 * 0.95)
    assert not any(time_rescaling_ks_test(t, lambda s: 50 / 3, 0.0, 9.0)[1] for t in trains)
