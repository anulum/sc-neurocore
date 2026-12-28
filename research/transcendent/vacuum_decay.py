# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — False vacuum decay field

"""Bubbles of true vacuum that spread over a grid, as a cellular automaton."""

import numpy as np
from dataclasses import dataclass


@dataclass
class FalseVacuumField:
    """Hold a square grid that starts in the false vacuum.

    Parameters
    ----------
    size : int
        Side length of the grid in cells.
    false_vacuum_val : float
        Value of a cell in the false vacuum.
    true_vacuum_val : float
        Value of a cell in the true vacuum.
    barrier_height : float
        Value that a neighbour has to exceed to turn a cell.
    """

    size: int
    false_vacuum_val: float = 0.0
    true_vacuum_val: float = 1.0
    barrier_height: float = 0.5

    def __post_init__(self):
        """Fill the grid with the false vacuum."""
        # Initialize in False Vacuum
        self.field = np.full((self.size, self.size), self.false_vacuum_val)

    def nucleate(self, x: int, y: int):
        """Put one cell into the true vacuum.

        Parameters
        ----------
        x, y : int
            Column and row of the cell. A cell outside the grid is ignored.
        """
        if 0 <= x < self.size and 0 <= y < self.size:
            self.field[y, x] = self.true_vacuum_val

    def step(self):
        """Turn each cell with one of its four neighbours above the barrier; edges are periodic."""
        # Simple Cellular Automaton rule for expansion
        # If neighbor is True, become True (Speed of Light expansion)

        # Create shifted views
        n = self.field
        top = np.roll(n, 1, axis=0)
        bottom = np.roll(n, -1, axis=0)
        left = np.roll(n, 1, axis=1)
        right = np.roll(n, -1, axis=1)

        # Max neighbor (if any neighbor is 1.0, become 1.0)
        # This simulates deterministic expansion
        max_neighbor = np.maximum.reduce([top, bottom, left, right])

        # Update: If neighbor is True Vacuum, flip self
        # (Simulating wall velocity = 1 grid unit per step)
        mask = max_neighbor > self.barrier_height
        self.field[mask] = self.true_vacuum_val

    def measure_energy(self) -> float:
        """Count the cells in the true vacuum.

        Returns
        -------
        float
            Number of cells, which stands for the energy set free.
        """
        return np.sum(self.field == self.true_vacuum_val)
