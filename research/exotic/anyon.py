# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Fibonacci anyon braiding layer

"""A state vector sized after the fusion space of Fibonacci anyons, and the phases of a swap."""

import numpy as np
from dataclasses import dataclass


@dataclass
class AnyonBraidLayer:
    """Apply the phases of a swap to a small state vector.

    The model is reduced: the vector has about ``phi ** (n_anyons - 2)`` entries, where ``phi`` is
    the golden ratio, and a swap multiplies its first two entries by fixed phases. Phases alone
    never change what :meth:`measure` returns.

    Parameters
    ----------
    n_anyons : int
        Number of anyons, which decides the length of the vector.
    """

    n_anyons: int

    def __post_init__(self):
        """Start in the first basis state and set the two phases."""
        # State vector in the fusion space
        # Dimension scales with Fibonacci sequence
        phi = (1 + np.sqrt(5)) / 2
        dim = int(np.round(phi ** (self.n_anyons - 2)))
        self.state = np.zeros(max(1, dim), dtype=complex)
        self.state[0] = 1.0  # Initial state

        # Braid generator (R-matrix)
        # Simplified rotation for demonstration
        self.R = np.array(
            [[np.exp(1j * np.pi * 0.8), 0], [0, np.exp(-1j * np.pi * 0.4)]], dtype=complex
        )

    def braid(self, i: int):
        """Multiply the first two amplitudes by the phases of a swap.

        Parameters
        ----------
        i : int
            Position of the pair. It has no effect: the model does the same for every pair.
        """
        # In this simplified model, we rotate the state vector
        # using the braiding generator logic.
        if len(self.state) >= 2:
            subspace = self.state[:2]
            self.state[:2] = self.R @ subspace

    def measure(self) -> np.ndarray:
        """Return how probable each basis state is.

        Returns
        -------
        np.ndarray
            Squared magnitudes of the amplitudes, with a sum of one.
        """
        probs = np.abs(self.state) ** 2
        return probs / np.sum(probs)
