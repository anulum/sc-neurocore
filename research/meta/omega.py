# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Sum of several system states, normalised to one vector

"""Several state vectors brought together in one of unit length."""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass


@dataclass
class OmegaIntegrator:
    """Add state vectors and scale the sum to unit length."""

    def unify(self, system_states: list[np.ndarray]) -> np.ndarray:
        """Add the states and divide by the length of the sum.

        The single states cannot be recovered from the result.

        Parameters
        ----------
        system_states : list of np.ndarray
            States of the same shape.

        Returns
        -------
        np.ndarray
            The scaled sum, or an empty array without states.
        """
        if not system_states:
            return np.array([])

        # Superposition of all states
        combined = np.sum(system_states, axis=0)
        # Normalize to the complex unit sphere representation
        phi = combined / (np.linalg.norm(combined) + 1e-9)
        return phi
