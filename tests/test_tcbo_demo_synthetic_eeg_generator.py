# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Oscillators of the TCBO demonstration

"""The oscillators follow the equation of the model with noise of the stated strength."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.experiments.tcbo_demo_engine import SyntheticEEGGenerator, order_parameter
from sc_neurocore.scpn.params import OMEGA_N, build_knm_matrix


def test_a_step_without_noise_is_an_euler_step() -> None:
    """Sum the coupling of each oscillator here once more, pair by pair."""
    generator = SyntheticEEGGenerator(dt=0.01, seed=3)
    generator.noise_amplitude = 0.0
    generator.set_coupling_scale(2.0)
    theta, push = generator.theta.copy(), np.linspace(-1.0, 1.0, 16)
    matrix = 2.0 * build_knm_matrix(16)
    expected = [
        theta[n]
        + 0.01
        * (
            OMEGA_N[n]
            + push[n]
            + sum(matrix[n, m] * np.sin(theta[m] - theta[n]) for m in range(16) if m != n)
        )
        for n in range(16)
    ]
    np.testing.assert_allclose(generator.step(push), np.mod(expected, 2.0 * np.pi))


@pytest.mark.parametrize("dt", [0.002, 0.02])
def test_the_noise_does_not_depend_on_the_time_step(dt: float) -> None:
    """After one second a random walk of 0.3 rad per root second has the variance 0.09."""
    generator = SyntheticEEGGenerator(N=300, dt=dt, seed=5)
    generator.set_coupling_scale(0.0)
    generator.omega = np.zeros(300)
    first = generator.theta.copy()
    last = generator.run(round(1.0 / dt))[-1]
    walk = (last - first + np.pi) % (2.0 * np.pi) - np.pi
    assert walk.var() == pytest.approx(0.09, rel=0.2)


def test_more_oscillators_repeat_the_layers() -> None:
    """The seventeenth oscillator has the frequency of the first layer."""
    omega = SyntheticEEGGenerator(N=20).omega
    np.testing.assert_array_equal(omega, np.concatenate([OMEGA_N, OMEGA_N[:4]]))


def test_the_changes_of_the_coupling() -> None:
    """Scale, boost and decay change the matrix by their factors."""
    base = build_knm_matrix(16)
    generator = SyntheticEEGGenerator()
    generator.set_coupling_scale(2.0)
    np.testing.assert_allclose(generator.K, 2.0 * base)
    generator.apply_alpha_boost(3.0)
    assert generator.K[1, 5] == pytest.approx(6.0 * base[1, 5])
    assert generator.K[5, 1] == pytest.approx(6.0 * base[5, 1])
    assert generator.K[2, 5] == pytest.approx(2.0 * base[2, 5])
    assert not generator.K.diagonal().any()
    generator.apply_coupling_decay(0.25)
    assert generator.K[2, 5] == pytest.approx(1.5 * base[2, 5])
    pair = SyntheticEEGGenerator(N=2)
    pair.apply_alpha_boost(3.0)
    np.testing.assert_array_equal(pair.K, build_knm_matrix(2))


def test_anaesthesia_weakens_scrambles_and_disturbs() -> None:
    """A tenth of the coupling is left, the phases are new and the noise is tenfold."""
    generator = SyntheticEEGGenerator()
    before = generator.theta.copy()
    generator.apply_anesthesia(0.9)
    np.testing.assert_allclose(generator.K, 0.1 * build_knm_matrix(16))
    assert not np.any(generator.theta == before)
    assert generator.noise_amplitude == pytest.approx(3.0)


def test_a_reset_with_a_seed_repeats_the_run() -> None:
    """The same seed gives the same phases, and none goes on with the random numbers."""
    generator = SyntheticEEGGenerator(seed=8)
    first = generator.run(20)
    generator.apply_anesthesia()
    generator.reset(seed=8)
    np.testing.assert_array_equal(generator.run(20), first)
    generator.reset()
    assert not np.any(generator.run(1)[0] == first[0])
    assert generator.get_order_parameter() == order_parameter(generator.theta)
    assert generator.run(0).shape == (0, 16)
