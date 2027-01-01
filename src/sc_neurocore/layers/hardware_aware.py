# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Hardware-aware training with defect injection

"""Hardware-aware SC layer with memristive defect modeling.

Simulates stuck-at faults and weight variability during training,
enabling the network to learn around hardware defects.

    from sc_neurocore.layers.hardware_aware import HardwareAwareSCLayer

    layer = HardwareAwareSCLayer(n_inputs=8, n_neurons=4, stuck_rate=0.05)
    output = layer.forward([0.3, 0.5, 0.7, 0.2, 0.8, 0.1, 0.6, 0.4])
"""

from __future__ import annotations

from dataclasses import dataclass

from typing import Any
import numpy as np

from .vectorized_layer import VectorizedSCLayer


@dataclass
class HardwareAwareSCLayer:
    """SC layer with memristive hardware defect injection.

    The layer keeps the weights that were programmed and derives from them the weights that the
    devices show: a stuck device shows 0 or 1, every other device its programmed weight plus an
    error of its own, clipped to ``[0, 1]``. The defects and errors are drawn once from ``seed``
    and stay with the device. The first weights and the bit streams come from NumPy's global
    generator.

    Attributes
    ----------
    n_inputs : int
        Number of input channels.
    n_neurons : int
        Number of output neurons.
    length : int, default=1024
        Bitstream length.
    stuck_rate : float, default=0.05
        Fraction of synapses with stuck-at faults (0 or 1). Default 0.05.
    variability : float, default=0.02
        Standard deviation of the additive error of a device. Default 0.02.
    seed : int, default=42
        Random seed for defect generation.
    """

    n_inputs: int
    n_neurons: int
    length: int = 1024
    stuck_rate: float = 0.05
    variability: float = 0.02
    seed: int = 42

    def __post_init__(self) -> None:
        """Build the backing layer and inject stuck-at and variability defects."""
        self._layer = VectorizedSCLayer(
            n_inputs=self.n_inputs,
            n_neurons=self.n_neurons,
            length=self.length,
            use_gpu=False,
        )
        self._programmed = self._layer.weights.copy()
        rng = np.random.RandomState(self.seed)
        shape = (self.n_neurons, self.n_inputs)

        # Stuck-at mask: True where synapse is stuck
        self.stuck_mask = rng.random(shape) < self.stuck_rate
        self.stuck_values = rng.choice([0.0, 1.0], size=shape)

        # The error of each device; it stays the same for every weight programmed into it.
        self._device_error = (
            np.random.RandomState(self.seed + 1).normal(0, self.variability, shape)
            if self.variability > 0
            else np.zeros(shape)
        )
        self._apply_defects()

    def _apply_defects(self) -> None:
        """Set the weights of the backing layer to what the devices show."""
        shown = np.clip(self._programmed + self._device_error, 0.0, 1.0)
        self._layer.weights = np.where(self.stuck_mask, self.stuck_values, shown)
        self._layer._refresh_packed_weights()

    def forward(self, input_values: list[float] | np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Run a forward pass through the defect-injected stochastic layer."""
        return self._layer.forward(input_values)

    def update_weights(self, gradient: np.ndarray[Any, Any], lr: float = 0.01) -> None:
        """Program new weights: one step of ``lr`` times ``gradient`` down from the old ones.

        Stuck synapses receive zero gradient, so the network learns around the defects.
        The programmed weights are clipped to ``[0, 1]``.
        """
        masked_gradient = gradient.copy()
        masked_gradient[self.stuck_mask] = 0.0
        self._programmed = np.clip(self._programmed - lr * masked_gradient, 0.0, 1.0)
        self._apply_defects()

    @property
    def weights(self) -> np.ndarray[Any, Any]:
        """Return the weights that the devices show; assigned weights are programmed into them."""
        return self._layer.weights

    @weights.setter
    def weights(self, values: np.ndarray[Any, Any]) -> None:
        """Program weights of the shape of the layer, each between 0 and 1."""
        programmed = np.array(values, dtype=np.float64)
        if programmed.shape != self.stuck_mask.shape:
            raise ValueError(
                f"weights must have shape {self.stuck_mask.shape}, got {programmed.shape}."
            )
        if not np.all((programmed >= 0.0) & (programmed <= 1.0)):
            raise ValueError("weights must lie between 0 and 1.")
        self._programmed = programmed
        self._apply_defects()

    @property
    def n_stuck(self) -> int:
        """Return the number of stuck-at synapses."""
        return int(self.stuck_mask.sum())

    @property
    def stuck_fraction(self) -> float:
        """Return the fraction of synapses that are stuck-at."""
        return float(self.stuck_mask.mean())
