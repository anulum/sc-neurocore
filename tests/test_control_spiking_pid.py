# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — PID controller with a number or spikes as its output

"""The PID controller's output, as a number and as three spike populations."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sc_neurocore.control import SpikingPID


def populations(spikes: np.ndarray[Any, Any]) -> list[float]:
    """Return the share of firing neurons in the P, I and D populations."""
    assert set(np.unique(spikes)) <= {0, 1}
    return [float(part.mean()) for part in np.split(spikes, 3)]


def test_the_output_is_the_sum_of_the_three_parts() -> None:
    """Three errors give the values that the PID formula gives by hand."""
    pid = SpikingPID(Kp=2.0, Ki=3.0, Kd=0.5, dt=0.1)
    # P: 2 e; I: 3 x 0.1 x the sum of the errors; D: 0.5 x the change / 0.1.
    assert pid.step(1.0) == pytest.approx(2.0 + 0.3 + 5.0)
    assert pid.step(1.0) == pytest.approx(2.0 + 0.6 + 0.0)
    assert pid.step(-1.0) == pytest.approx(-2.0 + 0.3 - 10.0)


def test_the_controlled_state_reaches_the_set_point() -> None:
    """A plant that integrates the output overshoots a little and ends at the set point."""
    pid = SpikingPID(Kp=0.5, Ki=0.01, Kd=0.001, dt=0.1)
    state = 0.0
    for _ in range(5_000):
        state += pid.step(1.0 - state) * 0.1
    assert state == pytest.approx(1.0, abs=1e-3)


@pytest.mark.parametrize("part", [0, 1, 2])
def test_each_population_fires_for_its_own_part(part: int) -> None:
    """With one gain alone only its population fires, at a tenth of the part's size."""
    gains = [0.0, 0.0, 0.0]
    gains[part] = [2.0, 20.0, 0.02][part]
    kp, ki, kd = gains
    pid = SpikingPID(Kp=kp, Ki=ki, Kd=kd, n_neurons=20_000, dt=0.1)
    shares = populations(pid.step_spike(2.0, np.random.RandomState(5)))
    expected = [0.0, 0.0, 0.0]
    # P: 2 x 2 = 4; I: 20 x 2 x 0.1 = 4; D: 0.02 x 2 / 0.1 = 0.4.
    expected[part] = [0.4, 0.4, 0.04][part]
    assert shares == pytest.approx(expected, abs=0.015)
    assert shares[part] > 0


def test_the_derivative_population_follows_the_change_of_the_error() -> None:
    """It fires when the error jumps, is silent while it stays, and fires again on a fall."""
    pid = SpikingPID(Kp=0.0, Ki=0.0, Kd=1.0, n_neurons=2_000, dt=1.0)
    source = np.random.RandomState(5)
    shares = [populations(pid.step_spike(error, source))[2] for error in (5.0, 5.0, 2.0, 2.0)]
    assert shares == pytest.approx([0.5, 0.0, 0.3, 0.0], abs=0.04)


def test_spikes_carry_the_size_and_not_the_sign() -> None:
    """Errors of opposite sign give the same spikes from the same random numbers."""
    one, other = (
        SpikingPID(n_neurons=200).step_spike(error, np.random.RandomState(3))
        for error in (4.0, -4.0)
    )
    assert one.sum() > 0
    np.testing.assert_array_equal(one, other)


def test_every_neuron_fires_from_a_part_of_ten() -> None:
    """The rate ends at one, however large the part is."""
    assert populations(SpikingPID(Kp=1.0, Ki=0.0, Kd=0.0).step_spike(10.0)) == [1.0, 0.0, 0.0]
    assert populations(SpikingPID(Kp=1.0, Ki=0.0, Kd=0.0).step_spike(1e9)) == [1.0, 0.0, 0.0]


def test_without_a_source_every_call_takes_the_same_random_numbers() -> None:
    """The default is the stream of seed 0, started again in each call."""
    pid = SpikingPID(Kd=0.0, Ki=0.0, Kp=1.0, n_neurons=50)
    first = pid.step_spike(5.0)
    np.testing.assert_array_equal(first, pid.step_spike(5.0))
    other = SpikingPID(Kd=0.0, Ki=0.0, Kp=1.0, n_neurons=50)
    np.testing.assert_array_equal(first, other.step_spike(5.0, np.random.RandomState(0)))


def test_both_outputs_move_the_same_state() -> None:
    """A step with spikes and a step with a number leave the controller alike."""
    spikes, number = SpikingPID(), SpikingPID()
    spikes.step_spike(0.7)
    number.step(0.7)
    assert spikes.step(-0.2) == number.step(-0.2)


def test_a_timestep_of_zero_has_no_derivative() -> None:
    """Without time there is no change to take, and nothing to add up."""
    assert SpikingPID(Kp=1.0, Ki=1.0, Kd=1.0, dt=0.0).step(3.0) == 3.0


def test_a_reset_controller_starts_again() -> None:
    """After a reset the first output is that of a new controller."""
    pid = SpikingPID()
    first = pid.step(1.0)
    assert pid.step(1.0) != first
    pid.reset()
    assert pid.step(1.0) == first
