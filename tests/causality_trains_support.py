# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Spike trains with a known chain of causes

"""Spike trains in which each one drives the next, for the tests of the causality measures."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def chained_trains(seed: int, steps: int = 3000) -> list[NDArray[np.int32]]:
    """Draw three trains, each with some spikes of the one before it ten steps later.

    Parameters
    ----------
    seed : int
        Seed of the random numbers.
    steps : int, default=3000
        Length of a train in steps.

    Returns
    -------
    list of NDArray[np.int32]
        The spike counts of the three trains.
    """
    rng = np.random.default_rng(seed)
    trains = (rng.random((3, steps)) < 0.1).astype(np.int32)
    for source, target in ((0, 1), (1, 2)):
        trains[target, 10:] += trains[source, :-10] * (rng.random(steps - 10) < 0.5)
    return list(trains)
