# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Spiking Neural ODE layer

"""Layer of spiking neurons whose membrane equation is integrated with adaptive steps.

The input is constant during an interval. Every neuron takes its own steps, chosen by an error
estimate, and the time at which it reaches the threshold is located inside the step; it is then
reset and goes on for the rest of the interval. The layer has no gradients.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import math

import numpy as np


@dataclass
class ODELIFDynamics:
    """Leaky integrate-and-fire membrane: ``dv/dt = -(v - v_rest) / tau_mem + I / C_mem``.

    A subclass may give another derivative. It has to depend only on the voltage and the input of
    the same neuron, element by element.

    Attributes
    ----------
    tau_mem : float, default=20.0
        Membrane time constant (ms).
    v_rest : float, default=0.0
        Resting potential, and the voltage after a reset of the layer.
    v_threshold : float, default=1.0
        Voltage at which a neuron spikes.
    v_reset : float, default=0.0
        Voltage after a spike; below the threshold.
    C_mem : float, default=1.0
        Membrane capacitance (normalised).
    """

    tau_mem: float = 20.0
    v_rest: float = 0.0
    v_threshold: float = 1.0
    v_reset: float = 0.0
    C_mem: float = 1.0

    def __post_init__(self) -> None:
        """Check the parameters."""
        for name in ("tau_mem", "C_mem"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"{name} must be finite and positive, got {value!r}")
        for name in ("v_rest", "v_threshold", "v_reset"):
            value = getattr(self, name)
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite, got {value!r}")
        if self.v_reset >= self.v_threshold:
            raise ValueError("v_reset must be below v_threshold")

    def dvdt(self, v: np.ndarray[Any, Any], I: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Compute the derivative of the membrane voltage.

        Parameters
        ----------
        v : np.ndarray[Any, Any]
            Voltage of every neuron.
        I : np.ndarray[Any, Any]
            Input of every neuron.

        Returns
        -------
        np.ndarray[Any, Any]
            Change of the voltage per ms.
        """
        derivative: np.ndarray[Any, Any] = -(v - self.v_rest) / self.tau_mem + I / self.C_mem
        return derivative


class SpikingODELayer:
    """Spiking layer with adaptive integration and located threshold crossings.

    The steps follow the third-order method of Bogacki and Shampine with its embedded
    second-order error estimate. A neuron's result does not depend on the other neurons.

    Parameters
    ----------
    n_inputs : int
        Number of inputs.
    n_neurons : int
        Number of neurons.
    dynamics : ODELIFDynamics | None, default=None
        Membrane equation, threshold and reset; ``None`` takes the defaults.
    dt_init : float, default=0.1
        Step that is tried first in every interval (ms); later steps are as long as the error
        allows.
    dt_min : float, default=0.001
        Smallest step (ms). A crossing is bracketed to this width and interpolated inside it.
    max_steps_per_interval : int, default=10000
        Number of steps after which an interval is given up.
    seed : int, default=42
        Seed of the random weights ``W``.
    tolerance : float, default=1e-06
        Largest estimated error of the voltage in one step.

    Raises
    ------
    ValueError
        If a number is outside its range.
    """

    def __init__(
        self,
        n_inputs: int,
        n_neurons: int,
        dynamics: ODELIFDynamics | None = None,
        dt_init: float = 0.1,
        dt_min: float = 0.001,
        max_steps_per_interval: int = 10_000,
        seed: int = 42,
        tolerance: float = 1e-6,
    ) -> None:
        for name, count in (
            ("n_inputs", n_inputs),
            ("n_neurons", n_neurons),
            ("max_steps_per_interval", max_steps_per_interval),
        ):
            if count < 1:
                raise ValueError(f"{name} must be at least 1, got {count!r}")
        for name, value in (("dt_init", dt_init), ("dt_min", dt_min), ("tolerance", tolerance)):
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"{name} must be finite and positive, got {value!r}")
        if dt_min > dt_init:
            raise ValueError("dt_min must not exceed dt_init")
        self.n_inputs = n_inputs
        self.n_neurons = n_neurons
        self.dynamics = dynamics or ODELIFDynamics()
        self.dt_init = dt_init
        self.dt_min = dt_min
        self.max_steps = max_steps_per_interval
        self.tolerance = tolerance

        rng = np.random.RandomState(seed)
        self.W = rng.randn(n_neurons, n_inputs) * np.sqrt(2.0 / n_inputs)
        self._v = np.full(n_neurons, self.dynamics.v_rest)

    def _advance(
        self, v: np.ndarray[Any, Any], I: np.ndarray[Any, Any], h: np.ndarray[Any, Any]
    ) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        """Return the voltage after steps of ``h`` and the estimate of its error.

        The estimate is the distance from the embedded second-order result. For the leaky membrane
        that distance is zero when the step equals the time constant, so it is never taken as less
        than an eighth of the distance from the midpoint rule, which has no such zero.
        """
        slope = self.dynamics.dvdt
        k1 = slope(v, I)
        k2 = slope(v + 0.5 * h * k1, I)
        k3 = slope(v + 0.75 * h * k2, I)
        new = v + h * (2.0 * k1 + 3.0 * k2 + 4.0 * k3) / 9.0
        k4 = slope(new, I)
        embedded = h * np.abs(-5.0 * k1 + 6.0 * k2 + 8.0 * k3 - 9.0 * k4) / 72.0
        error = np.maximum(embedded, np.abs(new - v - h * k2) / 8.0)
        if not np.isfinite(new).all():
            raise ValueError("the membrane voltage left the finite range")
        return new, error

    def _crossing(
        self, v: np.ndarray[Any, Any], I: np.ndarray[Any, Any], h: np.ndarray[Any, Any]
    ) -> np.ndarray[Any, Any]:
        """Return when each neuron reaches the threshold; it is at or above it after ``h``.

        The voltage of a neuron with constant input moves in one direction only, so there is one
        crossing in the step.
        """
        threshold = self.dynamics.v_threshold
        low, high = np.zeros_like(h), h.copy()
        while (wide := high - low > self.dt_min).any():
            middle = 0.5 * (low + high)
            above = self._advance(v, I, middle)[0] >= threshold
            high = np.where(wide & above, middle, high)
            low = np.where(wide & ~above, middle, low)
        before, after = self._advance(v, I, low)[0], self._advance(v, I, high)[0]
        rise = np.where(after > before, after - before, 1.0)
        part = np.clip((threshold - before) / rise, 0.0, 1.0)
        when: np.ndarray[Any, Any] = low + part * (high - low)
        return when

    def step(self, x: np.ndarray[Any, Any], interval: float = 1.0) -> np.ndarray[Any, Any]:
        """Integrate one interval with constant input and count the spikes.

        Parameters
        ----------
        x : np.ndarray[Any, Any]
            One value per input.
        interval : float, default=1.0
            Length of the interval (ms).

        Returns
        -------
        np.ndarray[Any, Any]
            Number of spikes of every neuron during the interval.

        Raises
        ------
        ValueError
            If the interval is not finite and positive, or the voltage does not stay finite.
        RuntimeError
            If the interval needs more than ``max_steps_per_interval`` steps; the voltages are
            then those before the call.
        """
        if not (math.isfinite(interval) and interval > 0.0):
            raise ValueError(f"interval must be finite and positive, got {interval!r}")
        current = self.W @ x
        v = self._v.copy()
        counts = np.zeros(self.n_neurons)
        left = np.full(self.n_neurons, float(interval))
        size = np.full(self.n_neurons, float(self.dt_init))
        for _ in range(self.max_steps):
            h = np.minimum(size, left)
            new, error = self._advance(v, current, h)
            taken = (error <= self.tolerance) | (h <= self.dt_min)
            fires = taken & (left > 0.0) & (new >= self.dynamics.v_threshold)
            if fires.any():
                h = np.where(fires, self._crossing(v, current, np.where(fires, h, 0.0)), h)
                new = np.where(fires, self.dynamics.v_reset, new)
                counts += fires
            v = np.where(taken, new, v)
            left = np.where(taken, np.maximum(left - h, 0.0), left)
            if not left.any():
                self._v = v
                return counts
            factor = 0.9 * np.cbrt(self.tolerance / np.maximum(error, 1e-3 * self.tolerance))
            size = np.clip(size * np.clip(factor, 0.2, 5.0), self.dt_min, interval)
        raise RuntimeError(
            f"{self.max_steps} steps left {left.max():.6g} ms of the interval; "
            "raise max_steps_per_interval or shorten the interval"
        )

    def forward(self, inputs: np.ndarray[Any, Any], interval: float = 1.0) -> np.ndarray[Any, Any]:
        """Reset the layer and process a sequence of inputs.

        Parameters
        ----------
        inputs : np.ndarray[Any, Any]
            One row of ``n_inputs`` values per interval.
        interval : float, default=1.0
            Length of an interval (ms).

        Returns
        -------
        np.ndarray[Any, Any]
            Number of spikes, one row per interval and one column per neuron.
        """
        self.reset()
        return np.array([self.step(x, interval) for x in inputs]).reshape(-1, self.n_neurons)

    def reset(self) -> None:
        """Reset membrane voltages to the configured resting potential."""
        self._v = np.full(self.n_neurons, self.dynamics.v_rest)

    @property
    def voltage(self) -> np.ndarray[Any, Any]:
        """Return a defensive copy of the current membrane voltages."""
        return self._v.copy()
