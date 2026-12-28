# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Vacuum fluctuation noise source

"""Random bits whose neighbouring channels are correlated, after the Casimir effect."""

import numpy as np
from dataclasses import dataclass


@dataclass
class VacuumNoiseSource:
    """Draw bits from noise in which each channel also hears the one before it.

    Parameters
    ----------
    dimension : int
        Number of channels.
    plate_distance : float
        The share of the neighbour is ``0.1 / plate_distance ** 4``.
    """

    dimension: int
    plate_distance: float = 1.0  # Smaller distance -> higher energy/correlation

    def generate_virtual_bits(self, length: int) -> np.ndarray:
        """Draw the bits of all channels.

        Parameters
        ----------
        length : int
            Number of bits of a channel.

        Returns
        -------
        np.ndarray
            Bytes with the shape ``(dimension, length)``. The probability of a one lies between 0.4
            and 0.6 and is one half on average.
        """
        # 1. Generate Raw Vacuum Noise (Gaussian White Noise)
        noise = np.random.normal(0, 1.0, (self.dimension, length))

        # 2. Apply Casimir-like correlation
        # The energy density is inversely proportional to distance^4
        energy_density = 1.0 / (self.plate_distance**4)

        # Correlation logic: nearby channels influence each other's fluctuations
        correlated_noise = noise + np.roll(noise, 1, axis=0) * (0.1 * energy_density)

        # 3. Rectification (Harvesting)
        # Convert balanced noise to biased bitstream (Probability p > 0.5)
        # This simulates the extraction of useful work/entropy
        harvested_probs = 0.5 + 0.1 * np.tanh(correlated_noise)

        rands = np.random.random(harvested_probs.shape)
        bits = (rands < harvested_probs).astype(np.uint8)

        return bits
