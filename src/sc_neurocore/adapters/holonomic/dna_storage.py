# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Interface for DNA Data Storage

"""Keep the bitstreams of the holonomic adapters as sequences of nucleotides."""

from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np


@dataclass
class DNAEncoder:
    """Write bitstreams as nucleotides and read them back.

    Two bits make one nucleotide: 00 is A, 01 is C, 10 is G and 11 is T. ``MAP`` holds that
    code and ``REV_MAP`` its inverse. ``mutation_rate`` is the chance that a nucleotide is
    replaced by a random one before it is read.
    """

    mutation_rate: float = 0.001

    MAP: ClassVar[dict[tuple[int, int], str]] = {(0, 0): "A", (0, 1): "C", (1, 0): "G", (1, 1): "T"}
    REV_MAP: ClassVar[dict[str, tuple[int, int]]] = {
        "A": (0, 0),
        "C": (0, 1),
        "G": (1, 0),
        "T": (1, 1),
    }

    def encode(self, bitstream: np.ndarray[Any, Any]) -> str:
        """Return the nucleotides of a bitstream.

        Parameters
        ----------
        bitstream : np.ndarray[Any, Any]
            Bits, each 0 or 1. An odd number of bits gets one zero at the end.

        Returns
        -------
        str
            One of the letters A, C, G and T for every two bits.
        """
        # Ensure even length
        if len(bitstream) % 2 != 0:
            bitstream = np.append(bitstream, [0])

        dna = []
        for i in range(0, len(bitstream), 2):
            pair = (bitstream[i], bitstream[i + 1])
            dna.append(self.MAP[pair])

        return "".join(dna)

    def decode(self, dna_str: str) -> np.ndarray[Any, Any]:
        """Return the bits of a sequence of nucleotides.

        Parameters
        ----------
        dna_str : str
            The letters A, C, G and T.

        Returns
        -------
        np.ndarray[Any, Any]
            Two bits of type uint8 for every letter.
        """
        bits: list[float] = []
        for char in dna_str:
            # Simulate mutation before decoding
            if np.random.random() < self.mutation_rate:
                char = np.random.choice(["A", "C", "T", "G"])

            pair = self.REV_MAP[char]
            bits.extend(pair)

        return np.array(bits, dtype=np.uint8)
