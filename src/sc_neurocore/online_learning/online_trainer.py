# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Online LIF layer and generic online trainer

"""Layers and a feedforward trainer that learn while the sequence runs.

OnlineLIFLayer updates its weights from eligibility traces; OnlineTrainer
stacks such layers into a trainable network.

All computation is O(1) in sequence length — no stored activations, no BPTT.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class OnlineLIFLayer:
    """Single LIF layer with online (eligibility-based) learning.

    Attributes
    ----------
    n_inputs : int
        Number of inputs.
    n_neurons : int
        Number of neurons.
    tau_mem : float, default=20.0
        Time constant of the membrane, in the unit of ``dt``.
    threshold : float, default=1.0
        Membrane value at which a neuron fires.
    lr : float, default=0.01
        Rate of the local weight updates.
    dt : float, default=1.0
        Time step.
    W : np.ndarray[Any, Any], default=field(init=False, repr=False)
        Weights, one row for each neuron.
    """

    n_inputs: int
    n_neurons: int
    tau_mem: float = 20.0
    threshold: float = 1.0
    lr: float = 0.01
    dt: float = 1.0

    W: np.ndarray[Any, Any] = field(init=False, repr=False)
    _v: np.ndarray[Any, Any] = field(init=False, repr=False)
    _spikes: np.ndarray[Any, Any] = field(init=False, repr=False)
    _trace: np.ndarray[Any, Any] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Draw the weights from a fixed seed and clear the state."""
        rng = np.random.RandomState(42)
        self.W = rng.randn(self.n_neurons, self.n_inputs) * np.sqrt(2.0 / self.n_inputs)
        self.reset()

    def reset(self) -> None:
        """Clear the membranes, the spikes and the traces; the weights stay."""
        self._v = np.zeros(self.n_neurons)
        self._spikes = np.zeros(self.n_neurons)
        self._trace = np.zeros((self.n_neurons, self.n_inputs))

    def step(self, x: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Forward one timestep. Returns spike vector."""
        alpha = np.exp(-self.dt / self.tau_mem)
        current = self.W @ x
        self._v = alpha * self._v + (1 - alpha) * current
        self._spikes = (self._v >= self.threshold).astype(np.float64)
        # Distance from the threshold when the neuron decided, before the reset moves it.
        pseudo = 1.0 / (1.0 + np.abs(self._v - self.threshold) * 5) ** 2
        self._v -= self._spikes * self.threshold
        self._trace = 0.95 * self._trace + np.outer(pseudo, x)
        spikes: np.ndarray[Any, Any] = self._spikes
        return spikes

    def apply_learning_signal(self, signal: np.ndarray[Any, Any]) -> None:
        """Apply a top-down learning signal to update weights.

        Parameters
        ----------
        signal : np.ndarray[Any, Any]
            Shape (n_neurons,).
            Per-neuron learning signal (e.g., error backprojected from output).
        """
        dW = np.outer(signal, np.ones(self.n_inputs)) * self._trace
        self.W -= self.lr * dW


@dataclass
class OnlineTrainer:
    """Feedforward online trainer: stacks OnlineLIFLayers with eligibility learning.

    Attributes
    ----------
    layer_sizes : list[int]
        Number of inputs, then the neurons of each layer.
    tau_mem : float, default=20.0
        Time constant of the membrane, in the unit of ``dt``.
    threshold : float, default=1.0
        Membrane value at which a neuron fires.
    lr : float, default=0.01
        Rate of the local weight updates.
    layers : list[OnlineLIFLayer], default=field(init=False, repr=False)
        The layers, from input to output.
    """

    layer_sizes: list[int]
    tau_mem: float = 20.0
    threshold: float = 1.0
    lr: float = 0.01

    layers: list[OnlineLIFLayer] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Build one layer between every two neighbouring sizes."""
        self.layers = []
        for i in range(len(self.layer_sizes) - 1):
            self.layers.append(
                OnlineLIFLayer(
                    n_inputs=self.layer_sizes[i],
                    n_neurons=self.layer_sizes[i + 1],
                    tau_mem=self.tau_mem,
                    threshold=self.threshold,
                    lr=self.lr,
                )
            )

    def reset(self) -> None:
        """Clear the state of every layer; the weights stay."""
        for layer in self.layers:
            layer.reset()

    def step(
        self, x: np.ndarray[Any, Any], target: np.ndarray[Any, Any] | None = None
    ) -> dict[str, Any]:
        """Forward one timestep through all layers with optional learning.

        Parameters
        ----------
        x : np.ndarray[Any, Any]
            Shape (n_input,).
        target : np.ndarray[Any, Any] | None, default=None
            Shape (n_output,).

        Returns
        -------
        dict[str, Any]
            ``output``, the spikes of the last layer, and ``loss`` when a target is given.
        """
        h = x
        for layer in self.layers:
            h = layer.step(h)

        result: dict[str, Any] = {"output": h.copy()}

        if target is not None:
            error = h - target
            result["loss"] = 0.5 * float(np.sum(error**2))
            # Propagate learning signal backward through layers
            signal = error
            for layer in reversed(self.layers):
                # The layer below is judged by the weights that made this answer.
                below = layer.W.T @ signal
                layer.apply_learning_signal(signal)
                signal = below

        return result

    def train_sequence(self, inputs: np.ndarray[Any, Any], targets: np.ndarray[Any, Any]) -> float:
        """Train on one sequence, return mean loss."""
        self.reset()
        total_loss = 0.0
        T: int = int(inputs.shape[0])
        for t in range(T):
            result = self.step(inputs[t], target=targets[t])
            total_loss += float(result.get("loss", 0.0))
        return total_loss / T

    @property
    def n_layers(self) -> int:
        """Number of trainable layers, one less than the listed sizes."""
        return len(self.layers)

    @property
    def memory_per_step(self) -> int:
        """Total parameters stored per timestep (O(1) in T)."""
        return sum(
            layer.n_neurons + layer.n_neurons + layer.n_neurons * layer.n_inputs
            for layer in self.layers
        )
