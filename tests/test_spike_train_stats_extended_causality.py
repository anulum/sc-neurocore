# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the causality measures against exact values

"""Causality measures against autoregressive processes whose causality is known.

The first process is ``x[t] = y[t-1] / 2 + a[t]``, ``y[t] = b[t]`` with noises of variance 1 and the
covariance 1/2. Without ``y`` the series ``x`` is a moving average of order one whose innovations have
the variance ``1 / (4 theta)`` with ``theta**2 - 5 theta + 1 = 0``, so every value below follows by hand.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sc_neurocore.analysis.spike_stats import (
    conditional_granger_causality,
    directed_transfer_function,
    pairwise_granger_causality,
    partial_directed_coherence,
    spectral_granger_causality,
)

BINS = 100_000
#: ``ln`` of the innovation variance ``1 / (4 theta)`` with ``theta**2 - 5 theta + 1 = 0``.
IN_TIME = float(np.log(0.25 / ((5.0 - np.sqrt(21.0)) / 2.0)))


@pytest.fixture(scope="module")
def driven() -> list[np.ndarray[Any, Any]]:
    """Return the driven series and its driver, both with a mean far from zero."""
    noise = np.random.default_rng(1).multivariate_normal([0, 0], [[1, 0.5], [0.5, 1]], BINS).T
    x, y = noise[0].copy(), noise[1]
    x[1:] += 0.5 * y[:-1]
    return [x + 7.0, y + 3.0]


def test_pairwise_causality_has_its_exact_value(driven: list[np.ndarray[Any, Any]]) -> None:
    """The driver explains the known share of the variance and the driven series nothing."""
    x, y = driven
    assert pairwise_granger_causality(y, x, bin_size=1) == pytest.approx(IN_TIME, abs=0.01)
    assert pairwise_granger_causality(x, y, bin_size=1) == pytest.approx(0.0, abs=1e-3)


def test_spectral_causality_has_its_exact_values(driven: list[np.ndarray[Any, Any]]) -> None:
    """At f the driver adds ``ln(p / (p - 3/16))`` with the power ``p = 5/4 + cos(2 pi f) / 2``."""
    causality = spectral_granger_causality(driven, bin_size=1, n_freqs=65)
    freqs = np.linspace(0.0, 0.5, 65)
    power = 1.25 + 0.5 * np.cos(2.0 * np.pi * freqs)
    np.testing.assert_allclose(causality[0, 1], np.log(power / (power - 0.1875)), atol=0.03)
    np.testing.assert_allclose(causality[1, 0], 0.0, atol=2e-3)
    np.testing.assert_array_equal(causality[[0, 1], [0, 1]], 0.0)


def test_the_mean_over_the_frequencies_is_the_causality_in_time(
    driven: list[np.ndarray[Any, Any]],
) -> None:
    """Geweke's decomposition: both measures agree although they are computed differently."""
    spectrum = spectral_granger_causality(driven, bin_size=1, n_freqs=129)[0, 1]
    mean = np.trapezoid(spectrum, dx=1.0 / 128)
    assert mean == pytest.approx(pairwise_granger_causality(driven[1], driven[0], 1), abs=1e-5)


def test_a_relay_explains_the_causality_of_its_source() -> None:
    """In the chain u to w to v the source halves the variance 3 to 2 only while w is unknown."""
    u, w, v = np.random.default_rng(2).normal(size=(3, BINS))
    w[1:] += u[:-1]
    v[1:] += w[:-1]
    assert pairwise_granger_causality(u, v, 1, 3) == pytest.approx(np.log(1.5), abs=0.01)
    assert conditional_granger_causality(u, v, w, 1, 3) == pytest.approx(0.0, abs=1e-3)
    assert conditional_granger_causality(w, v, u, 1, 3) == pytest.approx(np.log(2.0), abs=0.01)


def test_directed_measures_have_their_exact_values() -> None:
    """The coefficients [[1/2, 2/5], [0, 1/2]] give both measures by hand at every frequency."""
    x, y = np.random.default_rng(3).normal(size=(2, BINS))
    for t in range(1, BINS):
        y[t] += 0.5 * y[t - 1]
        x[t] += 0.5 * x[t - 1] + 0.4 * y[t - 1]
    trains = [x + 5.0, y - 2.0]
    own = np.abs(1.0 - 0.5 * np.exp(-2j * np.pi * np.array([0.0, 0.25, 0.5])))
    coupling = 0.4 / np.sqrt(0.16 + own**2)
    for measure in (partial_directed_coherence, directed_transfer_function):
        result = measure(trains, bin_size=1, order=1, n_freqs=3)
        np.testing.assert_allclose(result[0, 1], coupling, atol=0.02)
        np.testing.assert_allclose(result[1, 0], 0.0, atol=0.02)


def test_independent_trains_with_a_mean_show_nothing() -> None:
    """Counts of independent Poisson neurons have no causality at any frequency."""
    counts = list(np.random.default_rng(4).poisson(2.0, (3, 20_000)))
    assert pairwise_granger_causality(counts[0], counts[1], 1) < 2e-3
    off = ~np.eye(3, dtype=bool)
    assert spectral_granger_causality(counts, 1)[off].max() < 0.01
    assert partial_directed_coherence(counts, 1)[off].max() < 0.1
    assert directed_transfer_function(counts, 1)[off].max() < 0.1


def test_a_constant_train_is_no_cause() -> None:
    """A train without a change holds no information."""
    ones, target = np.ones(10), np.array([2, 0, 3, 1, 2, 0, 1, 3, 2, 1])
    assert pairwise_granger_causality(ones, target, 1, 1) == pytest.approx(0.0, abs=1e-12)
    np.testing.assert_allclose(partial_directed_coherence([ones, target], 1, 1)[1, 0], 0.0)


def test_a_model_with_more_unknowns_than_bins_gives_zero() -> None:
    """A fit through every point would look like a perfect cause."""
    source, target = np.random.default_rng(5).normal(size=(2, 16))
    assert pairwise_granger_causality(source, target, 1, 5) == 0.0
    assert pairwise_granger_causality(source, target, 1, 4) > 0.0


def test_a_target_that_explains_itself_has_no_cause() -> None:
    """A regular train leaves no error that a source could make smaller."""
    regular = np.tile([1.0, 0.0], 50)
    source = np.random.default_rng(6).normal(size=100)
    assert pairwise_granger_causality(source, regular, 1, 2) == 0.0


def test_an_undamped_rhythm_keeps_a_transfer_function() -> None:
    """Where ``A(f)`` is singular the rows still have the norm 1."""
    ramp = np.arange(400.0)
    result = directed_transfer_function([ramp, ramp[::-1]], 1, 1, n_freqs=2)
    np.testing.assert_allclose((result**2).sum(axis=1), 1.0)
