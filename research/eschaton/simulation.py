# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Nested universe simulation

"""Universes that hand a part of their resources to the simulations they start."""

import logging
from dataclasses import dataclass, field
from typing import List, Optional

logger = logging.getLogger(__name__)


@dataclass
class NestedUniverse:
    """Hold a budget of resources and the simulations started from it.

    Parameters
    ----------
    id : int
        Number of the universe, one more than that of its parent.
    computing_resources : float
        Resources that are left, in any unit.
    children : list of NestedUniverse
        Simulations that this universe started.
    """

    id: int
    computing_resources: float  # Simulated RAM/FLOPS
    children: List["NestedUniverse"] = field(default_factory=list)

    def spawn_simulation(self, overhead: float = 0.1) -> Optional["NestedUniverse"]:
        """Start a simulation with most of the remaining resources.

        Parameters
        ----------
        overhead : float
            Share of the resources that stays with the parent, from 0 to 1.

        Returns
        -------
        NestedUniverse or None
            The new universe, or None when less than one unit of resources is left.
        """
        if self.computing_resources < 1.0:
            logger.warning("Universe %d: Insufficient entropy to spawn sub-reality.", self.id)
            return None

        child_res = self.computing_resources * (1.0 - overhead)
        self.computing_resources -= child_res  # Consume for the simulation

        child_id = self.id + 1
        child = NestedUniverse(id=child_id, computing_resources=child_res)
        self.children.append(child)
        logger.info(
            "Universe %d -> Spawning Child Universe %d (Res: %.2f)", self.id, child_id, child_res
        )
        return child

    def run_recursive_step(self):
        """Visit every simulation below this one; a visit changes nothing."""
        # Logic here
        for child in self.children:
            child.run_recursive_step()
