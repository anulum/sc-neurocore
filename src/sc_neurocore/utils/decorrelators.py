# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Base class for bitstream decorrelators

"""Remove the correlation of a bitstream with its source."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from .rng import RNG


@dataclass
class Decorrelator(ABC):
    """Base class for bitstream decorrelators."""

    @abstractmethod
    def process(self, bitstream: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Return a stream of the same length with its correlation removed."""


@dataclass
class ShufflingDecorrelator(Decorrelator):
    """Decorrelates a bitstream by randomly shuffling bits within a window.

    This preserves the exact bit count (probability) but destroys temporal correlations.
    """

    window_size: int = 16
    seed: Optional[int] = None

    def __post_init__(self) -> None:
        """Start the random numbers from the seed."""
        self._rng = RNG(self.seed)

    def process(self, bitstream: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Return the stream with the bits of each window in a random order.

        A last window that is shorter than the others is shuffled by itself.

        Parameters
        ----------
        bitstream : np.ndarray[Any, Any]
            The bits.

        Returns
        -------
        np.ndarray[Any, Any]
            A new stream of the same length, type and number of ones.
        """
        shuffled = np.array(bitstream)
        for start in range(0, len(shuffled), self.window_size):
            self._rng.shuffle(shuffled[start : start + self.window_size])
        return shuffled


@dataclass
class LFSRRegenDecorrelator(Decorrelator):
    """Draw a new bitstream with the same estimated probability from a random source of its own."""

    seed: Optional[int] = None

    def __post_init__(self) -> None:
        """Start the random numbers from the seed."""
        self._rng = RNG(self.seed)

    def process(self, bitstream: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Return as many new bits, drawn with the mean of the stream."""
        p_est = bitstream.mean()
        # Regenerate. ``bernoulli`` is typed ``bool | ndarray`` (scalar for a
        # scalar draw); ``np.asarray`` narrows the sized draw to an array before
        # the dtype cast so the ``.astype`` union-attr does not reach mypy.
        regenerated: np.ndarray[Any, Any] = np.asarray(
            self._rng.bernoulli(p_est, size=len(bitstream)), dtype=np.uint8
        )
        return regenerated
