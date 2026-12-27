# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Multi-timescale / multi-clock SNN

"""Layers with a time constant per synapse, and networks whose layers run on clocks of their own.

`HetSynLayer` draws the time constants from a log-normal distribution, the shape that Deng et al. found in
the synaptic physiology data of the Allen Institute (HetSyn, arXiv:2508.11644), so one layer follows both
fast and slow changes. `MultiClockSNN` updates each layer only every so many steps.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class ClockDomain:
    """Description of a group of layers that run on the same clock.

    Attributes
    ----------
    name : str
        Name of the domain.
    tick_interval : int, default=1
        Steps between two updates of its layers.
    layers : list[str], default=field(default_factory=list)
        Names of its layers.
    """

    name: str
    tick_interval: int = 1
    layers: list[str] = field(default_factory=list)


class HetSynLayer:
    """Layer whose synapses each have a time constant of their own (HetSynLIF, arXiv:2508.11644).

    The current of every synapse decays at its own rate, and the potential of a neuron is the sum of its
    currents minus a reset current::

        I[i] = exp(-dt / tau[i]) * I[i] + w[i] * x[i]
        J    = exp(-dt / tau_reset) * J + threshold * (spike in the step before)
        v    = sum(I) - J

    With one time constant for all synapses and the reset it is a leaky integrate-and-fire neuron.

    Parameters
    ----------
    n_inputs : int
        Number of inputs.
    n_neurons : int
        Number of neurons.
    tau_mean : float, default=5.0
        Mean of the log-normal distribution of the time constants (ms). They are kept between 0.5 and
        100 ms.
    tau_std : float, default=1.0
        Standard deviation of the logarithm of the time constants; 0 gives all the same.
    threshold : float, default=1.0
        Potential at which a neuron fires, and size of the reset.
    seed : int, default=42
        Seed of the time constants and weights.
    tau_reset : float | None, default=None
        Time constant of the reset current (ms). None takes `tau_mean`.

    Notes
    -----
    `tau` and `W` hold the time constants and weights, one row per neuron, and `v` the potentials in the
    last step.
    """

    def __init__(
        self,
        n_inputs: int,
        n_neurons: int,
        tau_mean: float = 5.0,
        tau_std: float = 1.0,
        threshold: float = 1.0,
        seed: int = 42,
        tau_reset: float | None = None,
    ):
        self.n_inputs = n_inputs
        self.n_neurons = n_neurons
        self.threshold = threshold
        self.tau_reset = tau_mean if tau_reset is None else tau_reset

        rng = np.random.RandomState(seed)
        # The mean of a log-normal distribution lies tau_std**2 / 2 above the mean of the logarithm.
        log_tau = np.log(tau_mean) - tau_std**2 / 2 + tau_std * rng.randn(n_neurons, n_inputs)
        self.tau = np.clip(np.exp(log_tau), 0.5, 100.0)

        self.W = rng.randn(n_neurons, n_inputs) * np.sqrt(2.0 / n_inputs)
        self._traces: np.ndarray[Any, Any]
        self._reset_current: np.ndarray[Any, Any]
        self._spikes: np.ndarray[Any, Any]
        self.v: np.ndarray[Any, Any]
        self.reset()

    def step(self, x: np.ndarray[Any, Any], dt: float = 1.0) -> np.ndarray[Any, Any]:
        """Process one step.

        Parameters
        ----------
        x : np.ndarray[Any, Any]
            Spikes or values of the ``n_inputs`` inputs.
        dt : float, default=1.0
            Length of the step (ms).

        Returns
        -------
        np.ndarray[Any, Any]
            1.0 for every neuron that fires, 0.0 for the others.
        """
        self._traces = np.exp(-dt / self.tau) * self._traces + x[np.newaxis, :]
        self._reset_current = np.exp(-dt / self.tau_reset) * self._reset_current
        self._reset_current += self.threshold * self._spikes
        self.v = (self.W * self._traces).sum(axis=1) - self._reset_current
        self._spikes = (self.v >= self.threshold).astype(np.float64)
        spikes: np.ndarray[Any, Any] = self._spikes.copy()
        return spikes

    def reset(self) -> None:
        """Forget all currents and spikes."""
        self._traces = np.zeros((self.n_neurons, self.n_inputs))
        self._reset_current = np.zeros(self.n_neurons)
        self._spikes = np.zeros(self.n_neurons)
        self.v = np.zeros(self.n_neurons)

    @property
    def tau_stats(self) -> dict[str, float]:
        """Mean, standard deviation, smallest, largest and middle time constant (ms).

        Returns
        -------
        dict[str, float]
            The values under ``mean``, ``std``, ``min``, ``max`` and ``median``.
        """
        return {
            "mean": float(self.tau.mean()),
            "std": float(self.tau.std()),
            "min": float(self.tau.min()),
            "max": float(self.tau.max()),
            "median": float(np.median(self.tau)),
        }


class MultiClockSNN:
    """Chain of layers that each run on a clock of their own.

    A layer updates at every multiple of its interval. What arrives in between is added up and handed
    over at its next update, so no spike is lost, and an output counts once for the next layer.

    Parameters
    ----------
    layers : list[HetSynLayer]
        Layers from the input to the output.
    layer_names : list[str]
        One name per layer.
    clock_intervals : list[int] | None, default=None
        Steps between two updates of each layer. None updates all of them at every step.

    Raises
    ------
    ValueError
        If there is no layer, or not one name and one interval of at least 1 per layer.
    """

    def __init__(
        self,
        layers: list[HetSynLayer],
        layer_names: list[str],
        clock_intervals: list[int] | None = None,
    ):
        if clock_intervals is None:
            clock_intervals = [1] * len(layers)
        if not layers or not len(layers) == len(layer_names) == len(clock_intervals):
            raise ValueError("every layer needs a name and a clock interval, and there must be one")
        if min(clock_intervals) < 1:
            raise ValueError("clock intervals must be at least 1")
        self.layers = layers
        self.layer_names = layer_names
        self.clock_intervals = clock_intervals
        self._step_count: int
        self._waiting: list[np.ndarray[Any, Any]]
        self._output: np.ndarray[Any, Any]
        self.reset()

    def step(self, x: np.ndarray[Any, Any], dt: float = 1.0) -> np.ndarray[Any, Any]:
        """Process one step of the network.

        Parameters
        ----------
        x : np.ndarray[Any, Any]
            Input of the first layer.
        dt : float, default=1.0
            Length of the step (ms). A layer that updates every ``n`` steps sees steps of ``n * dt``.

        Returns
        -------
        np.ndarray[Any, Any]
            Output of the last layer at its latest update.
        """
        self._step_count += 1
        arriving: np.ndarray[Any, Any] | None = x
        for i, (layer, interval) in enumerate(zip(self.layers, self.clock_intervals, strict=True)):
            if arriving is not None:
                self._waiting[i] += arriving
            arriving = None
            if self._step_count % interval == 0:
                arriving = layer.step(self._waiting[i], dt=dt * interval)
                self._waiting[i] = np.zeros(layer.n_inputs)
        if arriving is not None:
            self._output = arriving
        return self._output.copy()

    def run(self, inputs: np.ndarray[Any, Any], dt: float = 1.0) -> np.ndarray[Any, Any]:
        """Reset the network and run it over a whole sequence.

        Parameters
        ----------
        inputs : np.ndarray[Any, Any]
            One row of input per step.
        dt : float, default=1.0
            Length of a step (ms).

        Returns
        -------
        np.ndarray[Any, Any]
            Output of the last layer after every step, one row per step.
        """
        self.reset()
        outputs = np.zeros((inputs.shape[0], self.layers[-1].n_neurons))
        for t, x in enumerate(inputs):
            outputs[t] = self.step(x, dt)
        return outputs

    def reset(self) -> None:
        """Set the clock to 0 and forget all that waits and all states of the layers."""
        self._step_count = 0
        self._waiting = [np.zeros(layer.n_inputs) for layer in self.layers]
        self._output = np.zeros(self.layers[-1].n_neurons)
        for layer in self.layers:
            layer.reset()
