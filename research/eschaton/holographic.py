# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Holographic boundary model

"""A cube of bits and its parity projection onto a square, after the holographic principle."""

import numpy as np
from dataclasses import dataclass


@dataclass
class HolographicBoundary:
    """Project a cube of bits onto a square.

    The projection keeps one parity bit for each column of the cube, so the cube cannot be recovered
    from it in general.

    Parameters
    ----------
    grid_size : int
        Side length of the cube and of the square.
    """

    grid_size: int = 10  # 3D side length

    def __post_init__(self):
        """Start with an empty cube and an empty square."""
        # The 'Bulk' (3D volume)
        self.bulk = np.zeros((self.grid_size, self.grid_size, self.grid_size), dtype=np.uint8)
        # The 'Boundary' (2D surface)
        self.boundary = np.zeros((self.grid_size, self.grid_size), dtype=np.uint8)

    def encode_to_boundary(self, bulk_data: np.ndarray):
        """Keep the cube and return the parity of each of its columns.

        Parameters
        ----------
        bulk_data : np.ndarray
            Cube of zeros and ones with sides of ``grid_size``.

        Returns
        -------
        np.ndarray
            Sum along the third axis modulo two, as bytes.
        """
        # Simplified projection: integrate along the Z-axis
        self.bulk = bulk_data
        # Boundary encodes the state of the bulk
        self.boundary = np.sum(self.bulk, axis=2) % 2  # Parity projection
        return self.boundary.astype(np.uint8)

    def reconstruct_bulk(self) -> np.ndarray:
        """Repeat the square along the third axis.

        Returns
        -------
        np.ndarray
            A cube in which every layer is the stored square. It equals the encoded cube only when
            that cube has the same bits in every layer and an odd number of layers.
        """
        # Simple back-projection for demo
        reconstruction = np.repeat(self.boundary[:, :, np.newaxis], self.grid_size, axis=2)
        return reconstruction
