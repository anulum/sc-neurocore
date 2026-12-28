# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Oracle layer for hyper-computation

"""Finite stand-ins for an oracle: they look at recorded values, not at an endless future."""

import numpy as np
from dataclasses import dataclass


@dataclass
class OracleLayer:
    """Answer questions about a stream from values that are already there."""

    def solve_halting(self, bitstream: np.ndarray) -> bool:
        """Tell whether the end of a stream is constant.

        Parameters
        ----------
        bitstream : np.ndarray
            Values in the order of time.

        Returns
        -------
        bool
            True when the last 100 values, or all of a shorter stream, are equal.
        """
        # In this simulation, we check the tail of the stream
        # This represents 'infinite time' access in a finite model.
        tail = bitstream[-100:]
        variance = np.var(tail)

        # If variance is 0, it has halted.
        return bool(variance == 0)

    def predictive_compute(self, current_data: np.ndarray, future_data: np.ndarray) -> np.ndarray:
        """Average values with the mean of later ones.

        Parameters
        ----------
        current_data : np.ndarray
            Values to adjust.
        future_data : np.ndarray
            Later values, of which only the mean counts.

        Returns
        -------
        np.ndarray
            Half of each value plus half of the mean.
        """
        future_prob = np.mean(future_data)
        # Influence current result with 'future' trend
        return current_data * 0.5 + future_prob * 0.5
