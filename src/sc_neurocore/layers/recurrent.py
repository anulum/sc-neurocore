# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — SC recurrent / reservoir layer (echo state network)

"""Stochastic-computing recurrent reservoir layer (echo state network)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from ..constants import (
    LAYER_DEFAULT_LENGTH,
    RESERVOIR_FEEDBACK_STRENGTH,
    RESERVOIR_INPUT_STRENGTH,
    RESERVOIR_SPECTRAL_RADIUS,
)
from ..neurons.stochastic_lif import StochasticLIFNeuron
from ..utils.bitstreams import BitstreamEncoder


@dataclass
class SCRecurrentLayer:
    """Stochastic-computing recurrent reservoir layer (echo state network).

    A step computes ``clip(W_in u + W_rec x, 0, 1)`` with floating-point rates; it draws no
    bitstreams, so ``length`` has no effect on the state. The recurrent weights are scaled
    to ``feedback_strength * spectral_radius``, as in Jaeger, GMD Report 148, 2001. Below a
    product of 1 the state forgets its start.

    Attributes
    ----------
    n_inputs : int
        Number of input channels (at least 1).
    n_neurons : int
        Number of reservoir neurons (at least 1).
    feedback_strength : float, default=RESERVOIR_FEEDBACK_STRENGTH
        Finite gain of the recurrent weights.
    input_strength : float, default=RESERVOIR_INPUT_STRENGTH
        Finite input drive gain.
    spectral_radius : float, default=RESERVOIR_SPECTRAL_RADIUS
        Spectral radius of the recurrent weights before the gain, finite and not negative.
    length : int, default=LAYER_DEFAULT_LENGTH
        Positive bitstream length of the encoders.
    seed : Optional[int], default=None
        Seed of the weights.
    """

    n_inputs: int
    n_neurons: int
    feedback_strength: float = RESERVOIR_FEEDBACK_STRENGTH
    input_strength: float = RESERVOIR_INPUT_STRENGTH
    spectral_radius: float = RESERVOIR_SPECTRAL_RADIUS
    length: int = LAYER_DEFAULT_LENGTH
    seed: Optional[int] = None

    def __post_init__(self) -> None:
        """Validate configuration parameters and initialise reservoir weights and encoders."""
        if self.n_inputs < 1 or self.n_neurons < 1:
            raise ValueError("n_inputs and n_neurons must be positive integers.")
        if self.length < 1:
            raise ValueError("length must be positive.")
        for name, val in (
            ("feedback_strength", self.feedback_strength),
            ("input_strength", self.input_strength),
            ("spectral_radius", self.spectral_radius),
        ):
            if isinstance(val, bool) or not math.isfinite(float(val)):
                raise ValueError(f"{name} must be finite, got {val!r}.")
        if self.spectral_radius < 0.0:
            raise ValueError(f"spectral_radius must not be negative, got {self.spectral_radius!r}.")

        rng = np.random.RandomState(self.seed)
        self.W_in = rng.uniform(0, 1, (self.n_neurons, self.n_inputs)) * self.input_strength
        # Positive weights have a positive spectral radius, so the division is safe.
        self.W_rec = rng.uniform(np.finfo(np.float64).tiny, 0.2, (self.n_neurons, self.n_neurons))
        radius = float(np.abs(np.linalg.eigvals(self.W_rec)).max())
        self.W_rec *= self.feedback_strength * self.spectral_radius / radius

        self.neurons = [
            StochasticLIFNeuron(seed=self.seed + i if self.seed is not None else None)
            for i in range(self.n_neurons)
        ]
        self.state = np.zeros(self.n_neurons)

        self.state_encoders = [
            BitstreamEncoder(x_min=0.0, x_max=1.0, length=self.length)
            for _ in range(self.n_neurons)
        ]
        self.input_encoders = [
            BitstreamEncoder(x_min=0.0, x_max=1.0, length=self.length) for _ in range(self.n_inputs)
        ]

    def step(self, input_vector: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Advance the reservoir by one timestep on a validated finite input vector.

        Parameters
        ----------
        input_vector : np.ndarray[Any, Any]
            Finite 1-D input array of shape ``(n_inputs,)``.

        Returns
        -------
        np.ndarray[Any, Any]
            Updated reservoir state vector of shape ``(n_neurons,)`` in ``[0, 1]``.

        Raises
        ------
        ValueError
            If ``input_vector`` does not have shape ``(n_inputs,)`` or contains
            non-finite entries; ``self.state`` remains unchanged.
        """
        vec = np.asarray(input_vector, dtype=np.float64)
        if vec.shape != (self.n_inputs,):
            raise ValueError(f"input_vector must have shape ({self.n_inputs},), got {vec.shape}.")
        if not np.all(np.isfinite(vec)):
            raise ValueError("input_vector must contain only finite values.")

        currents = np.dot(self.W_in, vec) + np.dot(self.W_rec, self.state)
        new_rates: np.ndarray[Any, Any] = np.clip(currents, 0.0, 1.0)
        self.state = new_rates
        return self.state

    def reset(self) -> None:
        """Reset the reservoir state vector to zeros."""
        self.state = np.zeros(self.n_neurons)
