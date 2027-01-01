# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Simulates a Photonic Stochastic Computing Layer

"""Make bitstreams from the simulated interference of two laser beams."""

from typing import Any
import numpy as np
from dataclasses import dataclass


@dataclass
class PhotonicBitstreamLayer:
    """Photonic source of stochastic bitstreams.

    Two balanced beams with a random phase between them interfere, and a comparator turns
    the intensity into a bit.

    Attributes
    ----------
    n_channels : int
        Number of independent channels.
    laser_power : float, default=1.0
        Largest intensity. The comparator is set in proportion, so the bits do not depend on it.
    """

    n_channels: int
    laser_power: float = 1.0

    def __post_init__(self) -> None:
        """Refuse a laser without power."""
        if not (np.isfinite(self.laser_power) and self.laser_power > 0.0):
            raise ValueError(f"laser_power must be positive and finite, got {self.laser_power}")

    def simulate_interference(self, length: int) -> np.ndarray[Any, Any]:
        """Simulate the interference of two laser beams with a random phase.

        Parameters
        ----------
        length : int
            Number of samples.

        Returns
        -------
        np.ndarray[Any, Any]
            Intensities from 0 to ``laser_power``, shape (n_channels, length): I1 + I2 +
            2 sqrt(I1 I2) cos(phi) with I1 = I2 = ``laser_power`` / 4 and a uniform phi.
        """
        phi = np.random.uniform(0, 2 * np.pi, (self.n_channels, length))
        return self.laser_power * (0.5 + 0.5 * np.cos(phi))

    def forward(
        self, input_probs: np.ndarray[Any, Any], length: int = 1024
    ) -> np.ndarray[Any, Any]:
        """Generate bitstreams whose share of ones is the input probability.

        The intensity lies near its ends more often than in the middle. It stays below the
        share sin²(pi p / 2) of its maximum with probability p, so the comparator stands there.

        Parameters
        ----------
        input_probs : np.ndarray[Any, Any]
            One probability for each channel; values outside 0 to 1 take the nearer end.
        length : int, default=1024
            Number of bits.

        Returns
        -------
        np.ndarray[Any, Any]
            Zeros and ones, shape (n_channels, length).

        Raises
        ------
        ValueError
            If the number of probabilities is not the number of channels.
        """
        input_probs = np.asarray(input_probs, dtype=np.float64)
        if input_probs.shape[0] != self.n_channels:
            raise ValueError(
                f"Input shape {input_probs.shape} does not match n_channels={self.n_channels}"
            )
        wanted = np.clip(input_probs, 0.0, 1.0)
        level = self.laser_power * np.sin(0.5 * np.pi * wanted) ** 2
        # A certain one also covers the intensity that reaches the maximum itself.
        level[wanted == 1.0] = np.inf
        bits: np.ndarray[Any, Any] = (self.simulate_interference(length) < level[:, None]).astype(
            np.uint8
        )
        return bits
