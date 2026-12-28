# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Closed timelike curve layer

"""The search for a message that a closed timelike curve sends back unchanged."""

import logging
import numpy as np
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class CTCLayer:
    """Look for a fixed point of a function on bits.

    Parameters
    ----------
    n_bits : int
        Number of bits of the message.
    max_iterations : int
        Number of times that the function is applied at most.
    """

    n_bits: int
    max_iterations: int = 100

    def compute_self_consistency(self, transform_func):
        """Apply a function to random bits until they stay the same.

        Parameters
        ----------
        transform_func : callable
            Takes and returns an array of ``n_bits`` zeros and ones.

        Returns
        -------
        np.ndarray
            The bits that the function leaves unchanged, or its last result if none were found.
        """
        # Initial guess for the 'future' message
        state = np.random.randint(0, 2, self.n_bits).astype(np.uint8)

        for i in range(self.max_iterations):
            prev_state = state.copy()

            # The transformation represents the universe's evolution
            # from T=0 to T=End, where the message is sent back.
            state = transform_func(state)

            # Check for convergence (Consistency)
            if np.array_equal(state, prev_state):
                logger.info("Self-Consistency found at iteration %d", i)
                return state

        logger.warning("Chronological Paradox: No stable state found.")
        return state
