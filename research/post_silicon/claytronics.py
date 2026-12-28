# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Programmable matter lattice

"""Units in a row that swap places by their load, after programmable matter."""

import numpy as np
from dataclasses import dataclass


@dataclass
class CatomLattice:
    """Hold a row of units, each with a number and a random load.

    Parameters
    ----------
    size : int
        Number of units.
    """

    size: int

    def __post_init__(self):
        """Give each unit its number and a random load from 0 to 1."""
        # 1D Lattice for simplicity. [0, 1, 2, 3...]
        self.catom_ids = np.arange(self.size)
        # Random initial data/load on catoms
        self.load = np.random.random(self.size)

    def reconfigure(self):
        """Swap neighbours once along the row, so that heavier loads move forwards.

        One call is one pass of a bubble sort; ``size - 1`` calls sort the row.
        """
        # Bubble sort style swap based on 'load'
        for i in range(self.size - 1):
            if self.load[i] < self.load[i + 1]:
                # Swap physically
                self.load[i], self.load[i + 1] = self.load[i + 1], self.load[i]
                self.catom_ids[i], self.catom_ids[i + 1] = self.catom_ids[i + 1], self.catom_ids[i]

    def get_topology(self) -> np.ndarray:
        """Return the numbers of the units in their present order.

        Returns
        -------
        np.ndarray
            The array itself, not a copy.
        """
        return self.catom_ids
