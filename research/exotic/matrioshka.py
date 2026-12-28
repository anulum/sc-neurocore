# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Matrioshka brain network

"""Nested shells that pass a signal outwards, after the idea of a Matrioshka brain."""

import numpy as np
from dataclasses import dataclass


@dataclass
class DysonSwarmNet:
    """Pass a signal through shells, each of which hands on four fifths of its result.

    Parameters
    ----------
    n_shells : int
        Number of shells, at least one.
    n_nodes_per_shell : int
        Number of values that a shell holds.
    """

    n_shells: int
    n_nodes_per_shell: int

    def __post_init__(self):
        """Start with every shell at zero."""
        # Each shell has its own compute field
        self.shells = [np.zeros(self.n_nodes_per_shell) for _ in range(self.n_shells)]

    def process(self, input_energy: np.ndarray) -> np.ndarray:
        """Send values from the innermost shell to the outermost one.

        Parameters
        ----------
        input_energy : np.ndarray
            Values that enter the innermost shell.

        Returns
        -------
        np.ndarray
            Hyperbolic tangent that the outermost shell holds.
        """
        data = input_energy
        for i in range(self.n_shells):
            # Shell i processes data and emits 'waste heat' (entropy) to Shell i+1
            # Simulation: Transformation + Loss
            processing = np.tanh(data)
            self.shells[i] = processing
            # Next shell receives processed signal as 'energy source'
            data = processing * 0.8  # 20% loss/entropy

        return self.shells[-1]
