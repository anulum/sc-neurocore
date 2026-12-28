# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Semantic vectors as bitstreams

"""Vectors of meaning turned into random bits, and bits turned back into a phrase."""

from dataclasses import dataclass
import numpy as np


@dataclass
class SymbiosisProtocol:
    """Translate between vectors, bits and phrases."""

    def encode_thought(self, semantic_vector: np.ndarray, urgency: float) -> np.ndarray:
        """Draw one bit for each value of a vector.

        Parameters
        ----------
        semantic_vector : np.ndarray
            Values from -1 to 1, which stand for probabilities from 0 to 1.
        urgency : float
            Raises each probability by this share, to one at most.

        Returns
        -------
        np.ndarray
            One byte, zero or one, for each value.
        """
        # Map vector [-1, 1] to prob [0, 1]
        probs = (semantic_vector + 1.0) / 2.0
        # Boost probability by urgency (Attention)
        probs = np.clip(probs * (1.0 + urgency), 0, 1)

        # Generate spike train
        rands = np.random.random(probs.shape)
        bits = (rands < probs).astype(np.uint8)
        return bits

    def decode_sensation(self, bitstream: np.ndarray) -> str:
        """Name the share of ones in a phrase.

        Parameters
        ----------
        bitstream : np.ndarray
            Zeros and ones.

        Returns
        -------
        str
            One of four phrases, for shares above 0.8, above 0.5, above 0.2 and the rest.
        """
        # Calculate 'activation'
        mean_activity = np.mean(bitstream)

        if mean_activity > 0.8:
            return "Sensation: FLASH OF INSIGHT (High Confidence)"
        elif mean_activity > 0.5:
            return "Sensation: Vague Intuition"
        elif mean_activity > 0.2:
            return "Sensation: Uncertainty"
        else:
            return "Sensation: Silence"
