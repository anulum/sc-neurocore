# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Discrete time crystal layer

"""Classical spins under a periodic drive, after a discrete time crystal."""

import numpy as np
from dataclasses import dataclass


@dataclass
class TimeCrystalLayer:
    """Flip spins in a ring and turn them by the field of their neighbours.

    A spin is a number from -1 to 1, and a turn changes the angle whose cosine it is. This map is
    classical; it does not solve the quantum model.

    Parameters
    ----------
    n_spins : int
        Number of spins in the ring.
    interaction_strength : float
        Angle by which a neighbour with the value 1 turns a spin, in radians.
    disorder_strength : float
        Largest size of the fixed angle that each spin adds, in radians.
    """

    n_spins: int
    interaction_strength: float = 1.0
    disorder_strength: float = 0.5

    def __post_init__(self):
        """Draw the spins as -1 or 1 and the fixed angle of each."""
        # Initial states {-1, 1}
        self.spins = np.random.choice([-1, 1], self.n_spins).astype(np.float32)
        # Random disorder (static)
        self.disorder = np.random.uniform(
            -self.disorder_strength, self.disorder_strength, self.n_spins
        )

    def drive(self, flip_pulse: bool = True):
        """Run one cycle: the flip, then the turn by the local field.

        Parameters
        ----------
        flip_pulse : bool
            Whether the spins are flipped first.

        Returns
        -------
        np.ndarray
            Values of the spins after the cycle.
        """
        # Step 1: Flip (approximate Pi-pulse)
        if flip_pulse:
            self.spins *= -1.0

        # Step 2: Local Interactions
        # H = Sum J*S_i*S_{i+1} + Sum h_i*S_i
        # For simplicity, we update phase/orientation
        # S_i = S_i * exp(j * H)
        # Here we use a simplified map:

        # Neighbor interaction (Circular)
        neighbors = np.roll(self.spins, 1)
        interaction = self.interaction_strength * neighbors

        # Total local field
        h = interaction + self.disorder

        # Evolution: Rotation by local field
        # In a real DTC, this is a unitary exp(-iHt)
        # Here we simulate rotation in 1D space:
        self.spins = np.cos(np.arccos(self.spins) + h)

        return self.spins

    def get_bitstream(self, cycles: int) -> np.ndarray:
        """Run cycles and record the sign of the first spin.

        Parameters
        ----------
        cycles : int
            Number of cycles.

        Returns
        -------
        np.ndarray
            For each cycle one if the first spin is above zero, else zero.
        """
        history = []
        for i in range(cycles):
            state = self.drive(flip_pulse=True)
            # Map back to {0, 1}
            history.append((state[0] > 0).astype(np.uint8))
        return np.array(history)
