# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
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

    A step computes ``clip(W_in u + W_rec x, 0, 1)`` with floating-point rates. With
    ``sampled`` it sees the input ``u`` and the state ``x`` as a circuit does, each as the
    share of ones in a bitstream of ``length`` bits; the sum has then the variance of these
    shares, which falls with the length. The recurrent weights are scaled to
    ``feedback_strength * spectral_radius``, as in Jaeger, GMD Report 148, 2001. Below a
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
        Positive bitstream length of the encoders, used with ``sampled``.
    seed : Optional[int], default=None
        Seed of the weights and the bitstreams.
    sampled : bool, default=False
        Whether a step draws the bitstreams of the inputs and the state.
    """

    n_inputs: int
    n_neurons: int
    feedback_strength: float = RESERVOIR_FEEDBACK_STRENGTH
    input_strength: float = RESERVOIR_INPUT_STRENGTH
    spectral_radius: float = RESERVOIR_SPECTRAL_RADIUS
    length: int = LAYER_DEFAULT_LENGTH
    seed: Optional[int] = None
    sampled: bool = False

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

        streams: list[int | None] = [None] * (self.n_neurons + self.n_inputs)
        if self.seed is not None:
            words = np.random.SeedSequence(self.seed).generate_state(len(streams))
            streams = [int(word) for word in words]
        encoders = [BitstreamEncoder(0.0, 1.0, self.length, seed) for seed in streams]
        self.state_encoders = encoders[: self.n_neurons]
        self.input_encoders = encoders[self.n_neurons :]

    def step(self, input_vector: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Advance the reservoir by one timestep on a validated finite input vector.

        Parameters
        ----------
        input_vector : np.ndarray[Any, Any]
            Finite 1-D input array of shape ``(n_inputs,)``, within [0, 1] with ``sampled``.

        Returns
        -------
        np.ndarray[Any, Any]
            Updated reservoir state vector of shape ``(n_neurons,)`` in ``[0, 1]``.

        Raises
        ------
        ValueError
            If ``input_vector`` does not have shape ``(n_inputs,)``, contains
            non-finite entries or holds a value that no bitstream can carry;
            ``self.state`` remains unchanged.
        """
        vec = np.asarray(input_vector, dtype=np.float64)
        if vec.shape != (self.n_inputs,):
            raise ValueError(f"input_vector must have shape ({self.n_inputs},), got {vec.shape}.")
        if not np.all(np.isfinite(vec)):
            raise ValueError("input_vector must contain only finite values.")

        state = self.state
        if self.sampled:
            if np.any((vec < 0.0) | (vec > 1.0)):
                raise ValueError("a sampled input_vector must be within [0, 1].")
            vec = self._shares(self.input_encoders, vec)
            state = self._shares(self.state_encoders, state)

        currents = np.dot(self.W_in, vec) + np.dot(self.W_rec, state)
        new_rates: np.ndarray[Any, Any] = np.clip(currents, 0.0, 1.0)
        self.state = new_rates
        return self.state

    @staticmethod
    def _shares(
        encoders: list[BitstreamEncoder], values: np.ndarray[Any, Any]
    ) -> np.ndarray[Any, Any]:
        """Return the share of ones in a bitstream of each value."""
        pairs = zip(encoders, values, strict=True)
        return np.array([encoder.encode(float(value)).mean() for encoder, value in pairs])

    def reset(self) -> None:
        """Reset the reservoir state vector to zeros."""
        self.state = np.zeros(self.n_neurons)
