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
    """One clock domain in a multi-clock SNN.

    Parameters
    ----------
    name : str
    tick_interval : int
        Steps between updates (1 = every step, 10 = every 10th step).
    layers : list of str
        Layer names assigned to this clock domain.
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
    """Multi-clock SNN with different temporal resolutions per layer.

    Parameters
    ----------
    layers : list of HetSynLayer
        Network layers.
    clock_domains : list of ClockDomain
        Clock domain assignments.
    """

    def __init__(
        self,
        layers: list[HetSynLayer],
        layer_names: list[str],
        clock_intervals: list[int] | None = None,
    ):
        self.layers = layers
        self.layer_names = layer_names
        if clock_intervals is None:
            clock_intervals = [1] * len(layers)
        self.clock_intervals = clock_intervals
        self._step_count = 0
        self._last_outputs: list[np.ndarray[Any, Any]] = [np.zeros(l.n_neurons) for l in layers]

    def step(self, x: np.ndarray[Any, Any], dt: float = 1.0) -> np.ndarray[Any, Any]:
        """Process one global timestep.

        Layers only update when their clock ticks.
        Between ticks, they hold their last output.

        Parameters
        ----------
        x : ndarray of shape (n_input,)

        Returns
        -------
        ndarray of shape (n_output,), final layer spikes
        """
        self._step_count += 1
        h = x.astype(np.float64)

        for i, (layer, interval) in enumerate(zip(self.layers, self.clock_intervals)):
            if self._step_count % interval == 0:
                spikes = layer.step(h, dt=dt * interval)
                self._last_outputs[i] = spikes
            h = self._last_outputs[i]

        return h

    def run(self, inputs: np.ndarray[Any, Any], dt: float = 1.0) -> np.ndarray[Any, Any]:
        """Run full sequence.

        Parameters
        ----------
        inputs : ndarray of shape (T, n_input)

        Returns
        -------
        ndarray of shape (T, n_output)
        """
        self.reset()
        T = inputs.shape[0]
        n_out = self.layers[-1].n_neurons
        outputs = np.zeros((T, n_out))
        for t in range(T):
            outputs[t] = self.step(inputs[t], dt)
        return outputs

    def reset(self) -> None:
        self._step_count = 0
        for i, layer in enumerate(self.layers):
            layer.reset()
            self._last_outputs[i] = np.zeros(layer.n_neurons)
