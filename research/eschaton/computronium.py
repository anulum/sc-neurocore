# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Physical limits of computing in a ball of matter

"""Limits on the information and the speed of computing in a ball of matter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np


@dataclass
class PlanckGrid:
    """Give the physical limits of a ball of matter.

    Parameters
    ----------
    volume_cm3 : float
        Volume of the ball in cubic centimetres.
    mass_kg : float
        Its mass in kilograms, which counts with its whole rest energy.
    """

    volume_cm3: float = 1.0
    mass_kg: float = 1.0

    # Speed of light, Planck constant (both exact in the SI) and gravitation (CODATA 2018).
    c: ClassVar[float] = 299_792_458.0
    h: ClassVar[float] = 6.626_070_15e-34
    G: ClassVar[float] = 6.674_30e-11

    def bekenstein_bound(self) -> float:
        """Return the most information that the ball can hold.

        The bound is ``2 * pi * R * E / (hbar * c * ln 2)``, with the radius ``R``, the energy ``E``
        and the reduced Planck constant ``hbar = h / (2 * pi)``.

        Returns
        -------
        float
            Information in bits.
        """
        radius_m = (3 * self.volume_cm3 / (4 * np.pi)) ** (1 / 3) * 0.01
        energy_j = self.mass_kg * self.c**2
        hbar = self.h / (2 * np.pi)
        return float((2 * np.pi * radius_m * energy_j) / (hbar * self.c * np.log(2)))

    def bremermann_limit(self) -> float:
        """Return the highest rate of computing of the mass, ``m * c**2 / h``.

        Returns
        -------
        float
            Rate in bits per second, about 1.36e50 for each kilogram.
        """
        return (self.mass_kg * self.c**2) / self.h

    def simulate_step(self) -> str:
        """Describe both limits; nothing is simulated.

        Returns
        -------
        str
            One line with the capacity and the speed.
        """
        capacity, speed = self.bekenstein_bound(), self.bremermann_limit()
        return f"Capacity: {capacity:.2e} bits, Speed: {speed:.2e} ops/s"
