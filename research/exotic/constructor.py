# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Universal constructor cell

"""A cell that copies itself together with its blueprint, after von Neumann's constructor."""

import numpy as np
from dataclasses import dataclass


@dataclass
class ConstructorCell:
    """Hold a blueprint that is copied and mutated.

    Parameters
    ----------
    id : int
        Number of the cell.
    blueprint : np.ndarray
        Instructions as zeros and ones.
    """

    id: int
    blueprint: np.ndarray  # Instructions

    def replicate(self) -> "ConstructorCell":
        """Make a cell with the next number and a copy of the blueprint.

        Returns
        -------
        ConstructorCell
            The new cell; the two blueprints share no memory.
        """
        # Simulation of self-replication
        return ConstructorCell(id=self.id + 1, blueprint=self.blueprint.copy())

    def mutate_blueprint(self, rate: float = 0.05):
        """Flip instructions at random, in place.

        Parameters
        ----------
        rate : float
            Probability that an instruction is flipped.
        """
        mask = np.random.random(self.blueprint.shape) < rate
        self.blueprint[mask] = 1 - self.blueprint[mask]
