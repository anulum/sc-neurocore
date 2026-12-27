# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — e-prop: eligibility propagation for O(1) memory training

"""E-prop: online learning for a recurrent layer of spiking neurons.

Every synapse keeps an eligibility trace: how much its weight has changed the voltage of its neuron,
times the pseudo-derivative of the spike, filtered like the readout. The error of the readout, sent
back through the readout weights, turns the trace into a change of the weight. The memory does not
grow with the length of the sequence.

Reference: Bellec et al. 2020, "A solution to the learning dilemma for recurrent networks of spiking
neurons" (Nature Communications).

E-prop leaves out how a spike changes later spikes through the recurrent weights. Without recurrent
weights it is the gradient that backpropagation through time gives with the same pseudo-derivative.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

#: Steepness of the pseudo-derivative ``1 / (1 + 5 |v - threshold|)**2``.
_STEEPNESS = 5.0


@dataclass
class EpropTrainer:
    """E-prop trainer for one recurrent layer of leaky neurons with a leaky readout.

    In every step the membrane follows ``v = a v + (1 - a) (W_in x + W_rec z)`` with the spikes ``z``
    of the step before, a neuron at the threshold fires and loses the threshold from its voltage, and
    the readout follows ``y = k y + (1 - k) W_out z``. ``a`` and ``k`` are ``exp(-dt / tau_mem)`` and
    ``exp(-dt / tau_trace)``.

    Attributes
    ----------
    n_inputs : int
        Number of inputs.
    n_neurons : int
        Number of neurons.
    n_outputs : int
        Number of outputs.
    tau_mem : float, default=20.0
        Time constant of the membrane (ms).
    tau_trace : float, default=20.0
        Time constant of the readout, and with it of the eligibility traces (ms).
    threshold : float, default=1.0
        Voltage at which a neuron fires.
    lr : float, default=0.01
        Learning rate.
    dt : float, default=1.0
        Time step (ms).
    W_in : np.ndarray[Any, Any], default=field(init=False, repr=False)
        Weights from the inputs, one row per neuron.
    W_rec : np.ndarray[Any, Any], default=field(init=False, repr=False)
        Weights between the neurons; the diagonal stays 0.
    W_out : np.ndarray[Any, Any], default=field(init=False, repr=False)
        Weights of the readout, one row per output.
    """

    n_inputs: int
    n_neurons: int
    n_outputs: int
    tau_mem: float = 20.0
    tau_trace: float = 20.0
    threshold: float = 1.0
    lr: float = 0.01
    dt: float = 1.0
    W_in: np.ndarray[Any, Any] = field(init=False, repr=False)
    W_rec: np.ndarray[Any, Any] = field(init=False, repr=False)
    W_out: np.ndarray[Any, Any] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Draw the weights and clear the state."""
        rng = np.random.RandomState(42)
        self.W_in = rng.randn(self.n_neurons, self.n_inputs) * np.sqrt(2.0 / self.n_inputs)
        self.W_rec = rng.randn(self.n_neurons, self.n_neurons) * np.sqrt(2.0 / self.n_neurons)
        np.fill_diagonal(self.W_rec, 0)
        self.W_out = rng.randn(self.n_outputs, self.n_neurons) * np.sqrt(2.0 / self.n_neurons)
        self.reset()

    def reset(self) -> None:
        """Clear the voltages, the readout and all traces; the weights stay."""
        self._v = np.zeros(self.n_neurons)
        self._spikes = np.zeros(self.n_neurons)
        self._output = np.zeros(self.n_outputs)
        # What the inputs, the recurrent spikes and the spikes have left in a membrane or readout.
        self._filtered_in = np.zeros(self.n_inputs)
        self._filtered_rec = np.zeros(self.n_neurons)
        self._filtered_out = np.zeros(self.n_neurons)
        self._eligibility_in = np.zeros((self.n_neurons, self.n_inputs))
        self._eligibility_rec = np.zeros((self.n_neurons, self.n_neurons))

    def step(
        self, x: np.ndarray[Any, Any], target: np.ndarray[Any, Any] | None = None
    ) -> dict[str, Any]:
        """Advance one time step, and learn from it when a target is given.

        Parameters
        ----------
        x : np.ndarray[Any, Any]
            One spike or rate per input.
        target : np.ndarray[Any, Any] | None, default=None
            Wanted readout, one value per output.

        Returns
        -------
        dict[str, Any]
            ``spikes`` and ``output``, and with a target ``loss``, half the squared error.
        """
        alpha = math.exp(-self.dt / self.tau_mem)
        kappa = math.exp(-self.dt / self.tau_trace)

        self._filtered_in = alpha * self._filtered_in + (1.0 - alpha) * x
        self._filtered_rec = alpha * self._filtered_rec + (1.0 - alpha) * self._spikes
        voltage = alpha * self._v + (1.0 - alpha) * (self.W_in @ x + self.W_rec @ self._spikes)
        # The pseudo-derivative belongs to the voltage that decides about the spike.
        slope = 1.0 / (1.0 + _STEEPNESS * np.abs(voltage - self.threshold)) ** 2
        self._spikes = (voltage >= self.threshold).astype(np.float64)
        self._v = voltage - self._spikes * self.threshold

        for trace, filtered in (
            (self._eligibility_in, self._filtered_in),
            (self._eligibility_rec, self._filtered_rec),
        ):
            trace *= kappa
            trace += (1.0 - kappa) * np.outer(slope, filtered)
        self._filtered_out = kappa * self._filtered_out + (1.0 - kappa) * self._spikes
        self._output = kappa * self._output + (1.0 - kappa) * (self.W_out @ self._spikes)

        result: dict[str, Any] = {"spikes": self._spikes.copy(), "output": self._output.copy()}
        if target is not None:
            error = self._output - target
            result["loss"] = 0.5 * float(np.sum(error**2))
            signal = (self.W_out.T @ error)[:, np.newaxis]
            self.W_in -= self.lr * signal * self._eligibility_in
            self.W_rec -= self.lr * signal * self._eligibility_rec
            np.fill_diagonal(self.W_rec, 0)
            self.W_out -= self.lr * np.outer(error, self._filtered_out)
        return result

    def train_sequence(self, inputs: np.ndarray[Any, Any], targets: np.ndarray[Any, Any]) -> float:
        """Clear the state and learn from every step of one sequence.

        Parameters
        ----------
        inputs : np.ndarray[Any, Any]
            One row of ``n_inputs`` values per step.
        targets : np.ndarray[Any, Any]
            One row of ``n_outputs`` values per step.

        Returns
        -------
        float
            Mean loss of the steps.
        """
        self.reset()
        losses = [self.step(x, target)["loss"] for x, target in zip(inputs, targets, strict=True)]
        return float(np.mean(losses))

    def predict_sequence(self, inputs: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Clear the state and run one sequence without learning.

        Parameters
        ----------
        inputs : np.ndarray[Any, Any]
            One row of ``n_inputs`` values per step.

        Returns
        -------
        np.ndarray[Any, Any]
            Readout, one row per step.
        """
        self.reset()
        return np.array([self.step(x)["output"] for x in inputs]).reshape(-1, self.n_outputs)

    @property
    def memory_per_step(self) -> int:
        """Count of the numbers that are kept from one step to the next, without the weights."""
        return sum(
            state.size
            for state in (
                self._v,
                self._spikes,
                self._output,
                self._filtered_in,
                self._filtered_rec,
                self._filtered_out,
                self._eligibility_in,
                self._eligibility_rec,
            )
        )
