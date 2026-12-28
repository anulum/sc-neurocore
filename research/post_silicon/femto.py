# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Switch on three colours after quarks

"""A switch on three states that are named after the colours of quarks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class FemtoSwitch:
    """Combine streams of the states 0 (red), 1 (green) and 2 (blue)."""

    def interact(
        self, quark_a: np.ndarray[Any, Any], quark_b: np.ndarray[Any, Any]
    ) -> np.ndarray[Any, Any]:
        """Combine two streams place by place.

        Two different colours give the third one, and two equal colours stay as they are.

        Parameters
        ----------
        quark_a, quark_b : np.ndarray
            Whole numbers from 0 to 2 of the same shape, or booleans for red and green.

        Returns
        -------
        np.ndarray
            Colours as whole numbers, in the type of ``quark_a`` unless that is boolean.
        """
        out: np.ndarray[Any, Any] = 1 * quark_a  # a copy in which booleans are numbers
        different = quark_a != quark_b
        # The three colours add up to 3. Taken from 3, no sum of two of them falls below zero, which
        # an unsigned type could not hold.
        out[different] = 3 - (out[different] + quark_b[different])
        return out

    def bit_to_quark(self, bitstream: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Turn zeros into red and ones into green.

        Parameters
        ----------
        bitstream : np.ndarray
            Zeros and ones.

        Returns
        -------
        np.ndarray
            A copy, because the numbers are the same.
        """
        return bitstream.copy()
