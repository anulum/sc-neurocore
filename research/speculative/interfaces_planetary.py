# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Planetary sensor grid

"""Measurements of a planet brought together on one grid of nodes."""

import numpy as np
from dataclasses import dataclass
from typing import Dict


@dataclass
class PlanetarySensorGrid:
    """Average measurements node by node.

    Parameters
    ----------
    n_nodes : int
        Number of nodes.
    """

    n_nodes: int = 1000000  # Default 1M nodes

    def aggregate_field(self, telemetry_data: Dict[str, np.ndarray]) -> np.ndarray:
        """Scale each measurement to its own range and average them.

        Parameters
        ----------
        telemetry_data : dict of str to np.ndarray
            Values by quantity, for the first nodes of the grid. There are at most ``n_nodes`` of
            each.

        Returns
        -------
        np.ndarray
            A value from 0 to 1 for each node. A node without a value counts as zero in the average.
        """
        field = np.zeros(self.n_nodes)
        count = 0
        for key, data in telemetry_data.items():
            # Assume data maps to regions or nodes
            # We normalize and accumulate
            norm_data = (data - np.min(data)) / (np.max(data) - np.min(data) + 1e-9)
            field[: len(norm_data)] += norm_data
            count += 1

        return field / count if count > 0 else field
