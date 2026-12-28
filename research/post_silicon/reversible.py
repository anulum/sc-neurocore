# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Reversible Toffoli layer

"""The Toffoli gate on bitstreams, and an AND gate that loses no information."""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass


@dataclass
class ReversibleLayer:
    """Compute with the gate ``(a, b, c) -> (a, b, c XOR (a AND b))``.

    The gate is its own inverse.
    """

    def toffoli_gate(
        self, a: np.ndarray, b: np.ndarray, c: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Apply the gate to three bitstreams.

        Parameters
        ----------
        a, b : np.ndarray
            Controls, as whole numbers or booleans.
        c : np.ndarray
            Target.

        Returns
        -------
        tuple of np.ndarray
            Both controls as they came, and the new target.
        """
        # c' = c XOR (a AND b)
        and_ab = np.bitwise_and(a, b)
        c_prime = np.bitwise_xor(c, and_ab)
        return a, b, c_prime

    def reverse_toffoli(
        self, a: np.ndarray, b: np.ndarray, c_prime: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Undo the gate by applying it again.

        Parameters
        ----------
        a, b : np.ndarray
            Controls.
        c_prime : np.ndarray
            Target that the gate returned.

        Returns
        -------
        tuple of np.ndarray
            Both controls and the original target.
        """
        return self.toffoli_gate(a, b, c_prime)

    def forward(self, input_a: np.ndarray, input_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute ``a AND b`` with a target that starts at zero.

        Parameters
        ----------
        input_a, input_b : np.ndarray
            Bitstreams of the same shape.

        Returns
        -------
        tuple
            The result, and the pair of inputs that is needed to undo the step.
        """
        # Ancilla 'c' is 0
        c = np.zeros_like(input_a)

        # Apply Toffoli
        a_out, b_out, res = self.toffoli_gate(input_a, input_b, c)

        # In reversible computing, we keep a_out and b_out to uncompute later
        # Here we just return the 'useful' result and 'garbage'
        return res, (a_out, b_out)
