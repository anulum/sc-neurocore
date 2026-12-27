# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for the logistic-map generator

"""The logistic map against its closed solution, its density and the dependence of its bits."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.chaos import ChaoticRNG

_N = 100_000
#: Six standard deviations of a share of _N bits whose sum varies 2.2 times as much as for
#: independent bits, the largest factor measured (p = 0.1).
_SHARE_TOLERANCE = 6.0 * np.sqrt(2.2 * 0.25 / _N)


def test_values_follow_the_closed_solution() -> None:
    """At r = 4 the n-th value is sin^2(2^n arcsin(sqrt(x)))."""
    values = ChaoticRNG(x=0.37, burn_in=0).random(15)
    angle = np.arcsin(np.sqrt(0.37))
    expected = np.sin(2.0 ** np.arange(1, 16) * angle) ** 2
    # An error doubles at each step: 2^15 times a rounding error of 1e-16.
    np.testing.assert_allclose(values, expected, rtol=0, atol=1e-10)


def test_values_have_the_arcsine_distribution() -> None:
    """The share of values below q is (2 / pi) arcsin(sqrt(q)), and the variance is 1/8."""
    values = ChaoticRNG().random(_N)
    for q in (0.01, 0.1, 0.5, 0.9, 0.99):
        expected = 2.0 / np.pi * np.arcsin(np.sqrt(q))
        assert np.mean(values < q) == pytest.approx(expected, abs=_SHARE_TOLERANCE)
    assert values.var() == pytest.approx(0.125, abs=_SHARE_TOLERANCE)


@pytest.mark.parametrize("p", [0.1, 0.3, 0.5, 0.8, 0.9])
def test_bits_have_the_share_and_the_dependence_of_the_text(p: float) -> None:
    """A share p of the bits is 1, and two neighbours are both 1 with max(p / 2, 2 p - 1)."""
    bits = ChaoticRNG().generate_bitstream(p, _N)
    assert bits.dtype == np.uint8
    assert bits.mean() == pytest.approx(p, abs=_SHARE_TOLERANCE)
    both = np.mean(bits[1:] & bits[:-1])
    assert both == pytest.approx(max(p / 2.0, 2.0 * p - 1.0), abs=_SHARE_TOLERANCE)


def test_certain_bits() -> None:
    """The probabilities 0 and 1 give only zeros and only ones."""
    assert not ChaoticRNG().generate_bitstream(0.0, 1000).any()
    assert ChaoticRNG().generate_bitstream(1.0, 1000).all()


def test_start_in_the_middle_does_not_die() -> None:
    """The start 1/2, which the map sends next to 1 and then next to 0, gives a full sequence."""
    generator = ChaoticRNG(x=0.5)
    assert generator.generate_bitstream(0.3, _N).mean() == pytest.approx(0.3, abs=_SHARE_TOLERANCE)


@pytest.mark.parametrize("x", [0.25, 0.75])
@pytest.mark.parametrize("burn_in", [0, 100])
def test_start_on_a_fixed_point_is_refused(x: float, burn_in: int) -> None:
    """The starts 1/4 and 3/4 give a constant sequence at r = 4 and are refused."""
    with pytest.raises(ValueError, match="fixed point"):
        ChaoticRNG(x=x, burn_in=burn_in)


@pytest.mark.parametrize("x", [0.0, 1.0, -0.1])
def test_start_outside_the_interval_is_refused(x: float) -> None:
    """A start must lie between 0 and 1, for a new generator and for a reset."""
    with pytest.raises(ValueError, match="x must be in"):
        ChaoticRNG(x=x)
    with pytest.raises(ValueError, match="x must be in"):
        ChaoticRNG().reset(x=x)


@pytest.mark.parametrize("r", [2.0, 3.2, 4.1])
def test_parameter_without_chaos_is_refused(r: float) -> None:
    """Below 3.57 the map runs into a cycle of length 2^k, and above 4 it leaves the interval."""
    with pytest.raises(ValueError, match="r must be in"):
        ChaoticRNG(r=r)


def test_bitstream_away_from_four_is_refused() -> None:
    """The transform to uniform values only holds at r = 4."""
    with pytest.raises(ValueError, match="needs r = 4"):
        ChaoticRNG(r=3.9).generate_bitstream(0.5, 10)


@pytest.mark.parametrize("p", [-0.1, 1.1, float("nan")])
def test_bitstream_refuses_what_is_no_probability(p: float) -> None:
    """A share of ones lies between 0 and 1."""
    with pytest.raises(ValueError, match="p must be in"):
        ChaoticRNG().generate_bitstream(p, 10)


def test_vectorised_values_come_from_separate_sequences() -> None:
    """Values one round apart obey the map, and no value occurs twice."""
    values = ChaoticRNG().random_vectorized(1003, n_maps=8)
    assert values.shape == (1003,)
    np.testing.assert_allclose(values[8:], 4.0 * values[:-8] * (1.0 - values[:-8]), atol=1e-15)
    assert np.unique(values).size == values.size


def test_vectorised_neighbours_are_independent() -> None:
    """Two neighbours from different sequences are both below the p-quantile with p^2."""
    values = ChaoticRNG().random_vectorized(_N, n_maps=8)
    low = values < np.sin(0.5 * np.pi * 0.3) ** 2
    assert low.mean() == pytest.approx(0.3, abs=_SHARE_TOLERANCE)
    assert np.mean(low[1:] & low[:-1]) == pytest.approx(0.09, abs=_SHARE_TOLERANCE)


def test_vectorised_calls_repeat_only_from_the_same_state() -> None:
    """A second call gives new values, and a generator from the same start gives the first ones."""
    generator = ChaoticRNG()
    first = generator.random_vectorized(100)
    assert np.intersect1d(first, generator.random_vectorized(100)).size == 0
    np.testing.assert_array_equal(first, ChaoticRNG().random_vectorized(100))


def test_vectorised_needs_a_sequence() -> None:
    """No sequence at all is refused."""
    with pytest.raises(ValueError, match="n_maps"):
        ChaoticRNG().random_vectorized(10, n_maps=0)


def test_lyapunov_exponent() -> None:
    """The exponent is ln 2 at r = 4 and negative on the cycle of three at r = 3.835."""
    # ln|4 (1 - 2 x)| has a variance of pi^2 / 12, so five standard deviations are 0.02.
    assert ChaoticRNG().lyapunov_exponent(50_000) == pytest.approx(np.log(2.0), abs=0.02)
    assert ChaoticRNG(r=3.835, burn_in=1000).lyapunov_exponent(3000) < 0.0


def test_lyapunov_exponent_passes_over_the_top_of_the_map() -> None:
    """At x = 1/2 the slope is 0 and the term is left out instead of ln 0."""
    assert ChaoticRNG(x=0.5, burn_in=0).lyapunov_exponent(1) == 0.0


def test_entropy_is_that_of_the_arcsine_distribution() -> None:
    """The entropy in 100 bins is that of the exact probabilities of the bins."""
    shares = np.diff(2.0 / np.pi * np.arcsin(np.sqrt(np.linspace(0.0, 1.0, 101))))
    expected = -np.sum(shares * np.log2(shares))
    # The estimate is low by (bins - 1) / (2 n ln 2) = 0.001 and varies by less.
    assert ChaoticRNG().shannon_entropy(_N, 100) == pytest.approx(expected, abs=0.01)


def test_autocorrelation_vanishes_at_four() -> None:
    """At r = 4 no lag shows a correlation, although each value fixes the next."""
    acf = ChaoticRNG().autocorrelation(_N, max_lag=20)
    assert acf[0] == 1.0
    np.testing.assert_allclose(acf[1:], 0.0, atol=6.0 / np.sqrt(_N))


def test_autocorrelation_of_a_cycle() -> None:
    """On the cycle of three at r = 3.835 every third lag has the correlation 1."""
    acf = ChaoticRNG(r=3.835, burn_in=2000).autocorrelation(3000, max_lag=6)
    np.testing.assert_allclose(acf[[3, 6]], 1.0, atol=0.01)
    assert np.all(acf[[1, 2, 4, 5]] < 0.0)


def test_autocorrelation_of_one_value() -> None:
    """A single value has no variance and reads 0, and more lags than values are refused."""
    np.testing.assert_array_equal(ChaoticRNG().autocorrelation(1, max_lag=0), [0.0])
    with pytest.raises(ValueError, match="max_lag"):
        ChaoticRNG().autocorrelation(5, max_lag=5)


def test_reset_starts_again() -> None:
    """A reset repeats the sequence, from the old start or from a new one."""
    generator = ChaoticRNG(x=0.37)
    first = generator.random(50)
    assert generator.state == first[-1]
    generator.reset()
    np.testing.assert_array_equal(generator.random(50), first)
    generator.reset(x=0.38)
    np.testing.assert_array_equal(generator.random(50), ChaoticRNG(x=0.38).random(50))
