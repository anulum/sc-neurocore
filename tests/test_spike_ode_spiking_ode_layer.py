# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the spiking ODE layer against exact solutions

"""The spiking ODE layer against the exact solutions of its membrane equations."""

from __future__ import annotations

from math import atan, exp, log, sqrt
from typing import Any

import numpy as np
import pytest

from sc_neurocore.spike_ode import ODELIFDynamics, SpikingODELayer

#: Inputs from far below the threshold to one spike every 0.2 ms.
DRIVES = [-0.4, 0.03, 0.055, 0.2, 0.21, 0.35, 5.0]


class QuadraticDynamics(ODELIFDynamics):
    """Quadratic integrate-and-fire: ``dv/dt = v**2 + I``."""

    def dvdt(self, v: np.ndarray[Any, Any], I: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Return the derivative of every neuron."""
        slope: np.ndarray[Any, Any] = v * v + I
        return slope


def _layer(drives: list[float], **options: Any) -> SpikingODELayer:
    """Make a layer in which an input of 1 gives each neuron its drive."""
    layer = SpikingODELayer(1, len(drives), **options)
    layer.W = np.array(drives)[:, np.newaxis]
    return layer


def _exact(drive: float, duration: float) -> tuple[int, float]:
    """Solve the default membrane: number of spikes and last voltage after ``duration`` ms."""
    tau, threshold = 20.0, 1.0
    end = drive * tau
    period = tau * log(end / (end - threshold)) if end > threshold else float("inf")
    spikes = int(duration // period)
    since = duration - spikes * period if spikes else duration
    return spikes, end * (1.0 - exp(-since / tau))


@pytest.mark.parametrize("intervals", [1, 200])
def test_spikes_and_voltages_agree_with_the_exact_solution(intervals: int) -> None:
    """200 ms, in one interval or in 200, give the exact counts and voltages."""
    layer = _layer(DRIVES)
    counts = sum(layer.step(np.ones(1), 200.0 / intervals) for _ in range(intervals))
    exact = [_exact(drive, 200.0) for drive in DRIVES]
    np.testing.assert_array_equal(counts, [spikes for spikes, _ in exact])
    np.testing.assert_allclose(layer.voltage, [v for _, v in exact], atol=1e-4)


@pytest.mark.parametrize("drive", DRIVES)
def test_a_neuron_does_not_depend_on_the_others(drive: float) -> None:
    """A neuron alone does what it does in the layer."""
    alone, together = _layer([drive]), _layer(DRIVES)
    place = DRIVES.index(drive)
    assert alone.step(np.ones(1), 50.0)[0] == together.step(np.ones(1), 50.0)[place]
    assert alone.voltage[0] == pytest.approx(together.voltage[place], abs=1e-12)


@pytest.mark.parametrize("dt_init", [0.001, 1.0, 20.0, 500.0])
def test_the_first_step_does_not_decide_the_result(dt_init: float) -> None:
    """A first step that is too short, one time constant or far too long is corrected."""
    layer = _layer([0.2], dt_init=dt_init)
    spikes, voltage = _exact(0.2, 200.0)
    assert layer.step(np.ones(1), 200.0)[0] == spikes
    assert layer.voltage[0] == pytest.approx(voltage, abs=1e-4)


def test_other_dynamics_spike_at_their_exact_times() -> None:
    """The quadratic neuron needs ``atan(threshold / sqrt(I)) / sqrt(I)`` for a spike."""
    drive, threshold = 0.04, 5.0
    period = atan(threshold / sqrt(drive)) / sqrt(drive)
    layer = _layer([drive], dynamics=QuadraticDynamics(v_threshold=threshold))
    assert layer.step(np.ones(1), 10.0 * period - 0.01)[0] == 9
    assert layer.step(np.ones(1), 0.02)[0] == 1


def test_a_neuron_above_the_threshold_spikes_at_once() -> None:
    """A resting potential above the threshold gives a spike at the start and then a rhythm."""
    layer = _layer([0.0], dynamics=ODELIFDynamics(v_rest=2.0))
    assert layer.step(np.ones(1), 0.01)[0] == 1
    assert layer.step(np.ones(1), 20.0 * log(2.0))[0] == 1


def test_forward_starts_at_rest_and_gives_one_row_per_interval() -> None:
    """A second pass over the same inputs repeats the first."""
    layer = SpikingODELayer(n_inputs=4, n_neurons=3)
    inputs = np.random.default_rng(7).random((20, 4))
    first = layer.forward(inputs, interval=5.0)
    assert first.shape == (20, 3)
    assert first.sum() > 0
    np.testing.assert_array_equal(layer.forward(inputs, interval=5.0), first)
    assert layer.forward(np.empty((0, 4))).shape == (0, 3)


def test_the_voltage_is_a_copy_and_a_reset_returns_to_rest() -> None:
    """Writing into the returned voltages changes nothing."""
    layer = _layer([0.03], dynamics=ODELIFDynamics(v_rest=-0.5))
    layer.step(np.ones(1))
    driven = layer.voltage
    assert driven[0] > -0.5
    layer.voltage[0] = 9.0
    assert layer.voltage[0] == driven[0]
    layer.reset()
    assert layer.voltage[0] == -0.5


def test_an_interval_that_needs_too_many_steps_is_refused() -> None:
    """The rest of an interval is never left out; the voltages stay as they were."""
    layer = _layer([5.0], max_steps_per_interval=20)
    layer.step(np.ones(1), 0.1)
    before = layer.voltage
    with pytest.raises(RuntimeError, match="20 steps left .* ms of the interval"):
        layer.step(np.ones(1), 100.0)
    np.testing.assert_array_equal(layer.voltage, before)


@pytest.mark.parametrize("interval", [0.0, -1.0, float("nan"), float("inf")])
def test_an_impossible_interval_is_refused(interval: float) -> None:
    """The length of an interval has to be finite and positive."""
    with pytest.raises(ValueError, match="interval must be finite and positive"):
        _layer([0.2]).step(np.ones(1), interval)


def test_an_input_that_is_not_finite_is_refused() -> None:
    """An infinite input gives no voltage; the state stays."""
    layer = _layer([0.2])
    with pytest.raises(ValueError, match="left the finite range"), np.errstate(invalid="ignore"):
        layer.step(np.array([np.inf]))
    assert layer.voltage[0] == 0.0


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"n_inputs": 0}, "n_inputs must be at least 1"),
        ({"n_neurons": 0}, "n_neurons must be at least 1"),
        ({"max_steps_per_interval": 0}, "max_steps_per_interval must be at least 1"),
        ({"dt_init": 0.0}, "dt_init must be finite and positive"),
        ({"dt_min": float("nan")}, "dt_min must be finite and positive"),
        ({"tolerance": -1.0}, "tolerance must be finite and positive"),
        ({"dt_init": 0.01, "dt_min": 0.1}, "dt_min must not exceed dt_init"),
    ],
)
def test_impossible_options_are_refused(options: dict[str, Any], message: str) -> None:
    """Every number outside its range is named."""
    with pytest.raises(ValueError, match=message):
        SpikingODELayer(**{"n_inputs": 1, "n_neurons": 1, **options})
