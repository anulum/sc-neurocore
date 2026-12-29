# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Repetition and surface codes on classical bitstreams

"""Protect bitstreams by copies, with a majority vote or the checks of a surface code.

Both classes work on classical bits. They model the bookkeeping of a code, not a quantum state.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


class QecShield:
    """Repetition code: every bit is kept in several copies and decoded by majority.

    Parameters
    ----------
    code_type : str, default="repetition"
        Name of the code. Only ``"repetition"`` exists here; ``SurfaceCodeShield`` holds the
        surface code.
    distance : int, default=3
        Number of copies. It must be odd, because an even number of copies can be tied. The
        code corrects ``(distance - 1) / 2`` flipped copies of a bit.

    Raises
    ------
    ValueError
        If the code is unknown or the distance is not a positive odd number.
    """

    def __init__(self, code_type: str = "repetition", distance: int = 3):
        if code_type != "repetition":
            raise ValueError(
                f"QecShield has no code {code_type!r}, only 'repetition'; "
                "use SurfaceCodeShield for the surface code"
            )
        if distance < 1 or distance % 2 == 0:
            raise ValueError(f"distance must be a positive odd number, not {distance}")
        self.code_type = code_type
        self.distance = distance

    def encode(self, bitstream: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Copy every bit ``distance`` times.

        Parameters
        ----------
        bitstream : np.ndarray[Any, Any]
            Bits with the shape (streams, length).

        Returns
        -------
        np.ndarray[Any, Any]
            Bits with the shape (streams, distance, length).
        """
        return np.repeat(bitstream[:, np.newaxis, :], self.distance, axis=1)

    def extract_syndromes(self, physical_bits: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Compare each copy with the next one.

        Parameters
        ----------
        physical_bits : np.ndarray[Any, Any]
            Bits with the shape (streams, distance, length).

        Returns
        -------
        np.ndarray[Any, Any]
            1 where two neighbouring copies differ, with the shape (streams, distance - 1, length).
        """
        syndromes: np.ndarray[Any, Any] = np.diff(physical_bits, axis=1) % 2
        return syndromes

    def decode(self, physical_bits: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Take the value that most copies of a bit have.

        Parameters
        ----------
        physical_bits : np.ndarray[Any, Any]
            Bits with the shape (streams, distance, length).

        Returns
        -------
        np.ndarray[Any, Any]
            Bits with the shape (streams, length).
        """
        decoded: np.ndarray[Any, Any] = (np.mean(physical_bits, axis=1) > 0.5).astype(np.uint8)
        return decoded

    def get_error_rate(self, syndromes: np.ndarray[Any, Any]) -> float:
        """Return the share of ones among the syndromes.

        Parameters
        ----------
        syndromes : np.ndarray[Any, Any]
            Result of ``extract_syndromes``.

        Returns
        -------
        float
            A value in [0, 1].
        """
        return float(np.mean(syndromes))


class SurfaceCodeShield:
    """Copies of a bit on the lattice of a rotated surface code, checked by its stabilisers.

    A bit is kept in ``distance`` squared data bits on a square lattice. The stabilisers are
    those of the rotated surface code: X on one half of the squares of a chessboard and Z on the
    other, with pairs at the edges, X above and below, Z on the left and on the right. They are
    as many as the data bits less one, and an X stabiliser shares an even number of data bits
    with every Z stabiliser, so all of them can be measured together.

    A classical bit has no phase. Both kinds of stabilisers therefore compare the same data
    bits, and their syndromes say how often the data bits disagree. Decoding takes the value of
    the majority, which corrects up to (``distance`` squared - 1) / 2 flips of a bit. That is
    more than the (``distance`` - 1) / 2 arbitrary errors that the quantum code corrects, whose
    decoder knows the syndromes alone.

    Parameters
    ----------
    distance : int, default=3
        Side of the lattice, an odd number from 3.

    Raises
    ------
    ValueError
        If the distance is even or below 3.

    References
    ----------
    .. [1] D. Horsman, A. G. Fowler, S. Devitt and R. Van Meter, "Surface code quantum
       computing by lattice surgery", New J. Phys. 14, 123011 (2012).
    """

    def __init__(self, distance: int = 3):
        if distance < 3 or distance % 2 == 0:
            raise ValueError("distance must be odd >= 3")
        self.distance = distance
        self.n_data = distance * distance
        # Every stabiliser is a list of the data bits it compares, numbered row by row.
        self.x_stabilizers, self.z_stabilizers = self._build_stabilizers(distance)

    @staticmethod
    def _build_stabilizers(d: int) -> tuple[list[list[int]], list[list[int]]]:
        """List the X and the Z stabilisers: the squares first, then the pairs at the edges."""
        squares = [(r, c) for r in range(d - 1) for c in range(d - 1)]
        corners = [
            [r * d + c, r * d + c + 1, (r + 1) * d + c, (r + 1) * d + c + 1] for r, c in squares
        ]
        x_stabs = [bits for (r, c), bits in zip(squares, corners, strict=True) if (r + c) % 2 == 0]
        z_stabs = [bits for (r, c), bits in zip(squares, corners, strict=True) if (r + c) % 2 == 1]
        last = (d - 1) * d
        # A pair lies beyond the edge of a square of the other kind and so continues the board.
        x_stabs += [[c, c + 1] for c in range(1, d - 1, 2)]
        x_stabs += [[last + c, last + c + 1] for c in range(0, d - 1, 2)]
        z_stabs += [[r * d, (r + 1) * d] for r in range(0, d - 1, 2)]
        z_stabs += [[r * d + d - 1, (r + 1) * d + d - 1] for r in range(1, d - 1, 2)]
        return x_stabs, z_stabs

    def encode(self, bitstream: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Copy every bit to all data bits of a lattice.

        Parameters
        ----------
        bitstream : np.ndarray[Any, Any]
            Bits with the shape (streams, length).

        Returns
        -------
        np.ndarray[Any, Any]
            Bits with the shape (streams, data bits, length).
        """
        return np.repeat(bitstream[:, np.newaxis, :], self.n_data, axis=1)

    def measure_syndrome(
        self, physical_bits: np.ndarray[Any, Any]
    ) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        """Compute the parity of the data bits of each stabiliser.

        Parameters
        ----------
        physical_bits : np.ndarray[Any, Any]
            Bits with the shape (streams, data bits, length).

        Returns
        -------
        tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]
            The syndromes of the X and of the Z stabilisers, each with the shape
            (streams, stabilisers, length). A 1 stands for an odd number of flips.
        """
        x_syn, z_syn = (
            np.stack(
                [np.bitwise_xor.reduce(physical_bits[:, bits, :], axis=1) for bits in stabilisers],
                axis=1,
            ).astype(np.uint8)
            for stabilisers in (self.x_stabilizers, self.z_stabilizers)
        )
        return x_syn, z_syn

    def decode(self, physical_bits: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Take the value that most data bits of a lattice have.

        Parameters
        ----------
        physical_bits : np.ndarray[Any, Any]
            Bits with the shape (streams, data bits, length).

        Returns
        -------
        np.ndarray[Any, Any]
            Bits with the shape (streams, length).
        """
        decoded: np.ndarray[Any, Any] = (np.mean(physical_bits, axis=1) > 0.5).astype(np.uint8)
        return decoded

    def get_error_rate(self, x_syn: np.ndarray[Any, Any], z_syn: np.ndarray[Any, Any]) -> float:
        """Estimate how often a data bit is flipped from the share of ones among the syndromes.

        A stabiliser of ``w`` data bits, each flipped with the probability ``p`` on its own,
        shows a 1 with the probability (1 - (1 - 2 p)**w) / 2. The estimate is the ``p`` for
        which the squares and the pairs of the lattice show the measured share.

        Parameters
        ----------
        x_syn : np.ndarray[Any, Any]
            Syndromes of the X stabilisers.
        z_syn : np.ndarray[Any, Any]
            Syndromes of the Z stabilisers.

        Returns
        -------
        float
            A value in [0, 0.5]. From a share of one half on, where the data bits say nothing
            about each other, it is 0.5. Flips with the probability 1 - ``p`` give the same
            syndromes as with ``p`` and therefore the same estimate.
        """
        share = float((np.mean(x_syn) + np.mean(z_syn)) / 2)
        if share >= 0.5:
            return 0.5
        squares = (self.distance - 1) / (self.distance + 1)
        pairs = 1.0 - squares
        # The mean over all stabilisers gives squares * u**2 + pairs * u = 1 - 2 share.
        u = (math.sqrt(pairs**2 + 4.0 * squares * (1.0 - 2.0 * share)) - pairs) / (2.0 * squares)
        return (1.0 - math.sqrt(min(u, 1.0))) / 2.0
