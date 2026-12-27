# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — the random stream of the stochastic benchmark programs from its bit sequence
"""The sixteen-bit generator of the stochastic models, computed from its bit sequence instead of a register."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

#: The generator x^16 + x^14 + x^13 + x^11 + 1 is primitive: its sequence repeats after this many bits.
PERIOD = 2**16 - 1

#: The bits by which one draw moves the register.
BITS_OF_A_DRAW = 8


def lfsr16_registers(seed: int, draws: int) -> npt.NDArray[np.int64]:
    """Return the register after each of the first draws.

    The register always holds sixteen successive bits of one periodic sequence, and a draw moves it by eight bits.

    Parameters
    ----------
    seed : int
        The first register, from 1 to 65535.
    draws : int
        The number of draws.

    Returns
    -------
    npt.NDArray[np.int64]
        One register for each draw.
    """
    bits = [(seed >> place) & 1 for place in range(16)]
    for place in range(PERIOD - 16):
        bits.append(bits[place] ^ bits[place + 2] ^ bits[place + 3] ^ bits[place + 5])
    sequence = np.array(bits, dtype=np.int64)
    starts = BITS_OF_A_DRAW * np.arange(1, draws + 1)
    registers = np.zeros(draws, dtype=np.int64)
    for place in range(16):
        registers += sequence[(starts + place) % PERIOD] << place
    return registers


__all__ = ["BITS_OF_A_DRAW", "PERIOD", "lfsr16_registers"]
