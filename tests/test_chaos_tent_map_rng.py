# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for the tent-map generator

"""The tent map against exact arithmetic, its interval and the uniform distribution."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

from sc_neurocore.chaos import TentMapRNG


def test_values_follow_the_map() -> None:
    """The first values equal those of exact fractions."""
    exact, expected = Fraction(0.37), []
    for _ in range(12):
        exact = Fraction(1.9999) * min(exact, 1 - exact)
        expected.append(float(exact))
    # An error doubles at each step: 2^12 times a rounding error of 1e-16.
    values = TentMapRNG(burn_in=0).random(12)
    np.testing.assert_allclose(values, expected, rtol=0, atol=1e-11)


@pytest.mark.parametrize("mu", [1.5, 1.9, 1.9999])
def test_values_fill_the_interval_of_the_map(mu: float) -> None:
    """After the burn-in all values lie between mu (1 - mu / 2) and mu / 2, and come near both."""
    values = TentMapRNG(mu=mu).random(100_000)
    low, high = mu * (1.0 - mu / 2.0), mu / 2.0
    assert low - 1e-12 <= values.min() < low + 1e-3
    assert high - 1e-3 < values.max() <= high + 1e-12


@pytest.mark.parametrize("p", [0.1, 0.5, 0.9])
def test_share_of_ones(p: float) -> None:
    """A share p of the bits is 1, but for the 0.001 by which the values are not uniform."""
    bits = TentMapRNG().generate_bitstream(p, 100_000)
    assert bits.dtype == np.uint8
    # Six standard deviations as for the logistic map, whose uniform values obey the same map.
    assert bits.mean() == pytest.approx(p, abs=0.001 + 6.0 * np.sqrt(2.2 * 0.25 / 100_000))


def test_state_next_to_zero_is_moved() -> None:
    """A state that would need many steps to leave 0 is set to 1e-10."""
    assert TentMapRNG(x=1e-20, burn_in=0).random(1)[0] == 1e-10


@pytest.mark.parametrize("mu", [0.5, 1.0, 2.0, 2.1])
def test_slope_outside_its_range_is_refused(mu: float) -> None:
    """A slope of 2 loses one bit a step and ends, so only values between 1 and 2 are taken."""
    with pytest.raises(ValueError, match="mu must be in"):
        TentMapRNG(mu=mu)


@pytest.mark.parametrize("x", [0.0, 1.0])
def test_start_outside_the_interval_is_refused(x: float) -> None:
    """A start must lie between 0 and 1, for a new generator and for a reset."""
    with pytest.raises(ValueError, match="x must be in"):
        TentMapRNG(x=x)
    with pytest.raises(ValueError, match="x must be in"):
        TentMapRNG().reset(x=x)


def test_bitstream_refuses_what_is_no_probability() -> None:
    """A share of ones lies between 0 and 1."""
    with pytest.raises(ValueError, match="p must be in"):
        TentMapRNG().generate_bitstream(1.5, 10)


def test_reset_starts_again() -> None:
    """A reset repeats the sequence, from the old start or from a new one."""
    generator = TentMapRNG(x=0.37)
    first = generator.random(50)
    assert generator.state == first[-1]
    generator.reset()
    np.testing.assert_array_equal(generator.random(50), first)
    generator.reset(x=0.38)
    np.testing.assert_array_equal(generator.random(50), TentMapRNG(x=0.38).random(50))
