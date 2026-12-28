# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Computing at the heat death of the universe

"""A layer that passes bits on for as long as its store of energy lasts."""

import numpy as np
from dataclasses import dataclass


@dataclass
class HeatDeathLayer:
    """Pass bits on at the price of energy that is never renewed.

    Each one bit costs ``min_energy_threshold``, the stand-in for Landauer's limit, and each step
    wastes a share of what is left.

    Parameters
    ----------
    initial_energy : float
        Energy at the start, in the unit of the threshold.
    entropy_rate : float
        Share of the remaining energy that a step wastes, from 0 to 1.
    min_energy_threshold : float
        Cost of a one bit, and the energy below which nothing is passed on.
    """

    initial_energy: float = 1.0
    entropy_rate: float = 0.01
    min_energy_threshold: float = 1e-6

    def __post_init__(self):
        """Start with the whole energy and no bits passed on."""
        self.energy = self.initial_energy
        self.processed_bits = 0

    def compute_step(self, bitstream: np.ndarray) -> np.ndarray:
        """Pass a bitstream on and pay for its one bits.

        Parameters
        ----------
        bitstream : np.ndarray
            Zeros and ones.

        Returns
        -------
        np.ndarray
            The same bits while the energy covers them. When it no longer does, the rest of the
            energy is used up and the bits are scaled by the share it covered and rounded down, so
            ones become zeros. Below the threshold only zeros come out.
        """
        if self.energy < self.min_energy_threshold:
            return np.zeros_like(bitstream)  # System dead

        # Cost of computation (Landauer's principle approx)
        # We assume we can get very close to reversible limit
        cost = self.min_energy_threshold * np.sum(bitstream)

        if self.energy >= cost:
            self.energy -= cost
            # Entropy increase (Waste heat)
            self.energy -= self.entropy_rate * self.energy
            self.processed_bits += np.sum(bitstream)

            # Simple identity op for demo, but represents 'survival'
            return bitstream
        else:
            # Partial computation
            fraction = self.energy / cost
            self.energy = 0
            # Return partial signal (fading out)
            return (bitstream * fraction).astype(np.uint8)

    def status(self) -> str:
        """Describe the remaining energy and the bits passed on.

        Returns
        -------
        str
            One line with both figures.
        """
        return f"Energy: {self.energy:.6f}, Total Bits Processed: {self.processed_bits}"
