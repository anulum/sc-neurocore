# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Synthetic cell computer

"""Two substances in a cell that react to a third one."""

from dataclasses import dataclass


@dataclass
class CellularComputer:
    """Count the molecules of two reactants.

    Parameters
    ----------
    n_molecules_a, n_molecules_b : int
        Molecules of each reactant in the cell.
    reaction_rate : float
        Reactions in a step for each pair of molecules.
    """

    n_molecules_a: int = 0
    n_molecules_b: int = 0
    reaction_rate: float = 0.1

    def step(self, inject_a: int, inject_b: int) -> int:
        """Add molecules and let them react.

        Parameters
        ----------
        inject_a, inject_b : int
            Molecules that are added.

        Returns
        -------
        int
            Molecules of the product, ``reaction_rate * a * b`` rounded down and at most as many as
            the scarcer reactant has.
        """
        self.n_molecules_a += inject_a
        self.n_molecules_b += inject_b

        # Collision probability depends on concentrations
        # P_react ~ k * [A] * [B]

        potential_reactions = int(self.reaction_rate * self.n_molecules_a * self.n_molecules_b)

        # Limit by available substrate
        actual_reactions = min(potential_reactions, self.n_molecules_a, self.n_molecules_b)

        # Consume
        self.n_molecules_a -= actual_reactions
        self.n_molecules_b -= actual_reactions

        return actual_reactions
