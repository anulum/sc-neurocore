# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Firing statistics of the neurons of the identity substrate

"""Firing rate and variability of single neurons, averaged over a population.

A step in which any neuron of a population fires says little about the neurons: with 500 of them at
10 Hz, 99 steps of 100 hold a spike. The bounds of the Director are those of one neuron, so each
neuron is measured for itself.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from sc_neurocore.spike_train_statistics import cv_isi, fano_factor

FANO_WINDOW_MS = 50.0


def _mean(values: list[float]) -> float:
    """Return the mean of the values that are numbers, or NaN when none is."""
    known = [value for value in values if not math.isnan(value)]
    return sum(known) / len(known) if known else math.nan


def neuron_dynamics(spikes: np.ndarray[Any, Any], dt: float) -> dict[str, float]:
    """Measure each neuron and return the means.

    Parameters
    ----------
    spikes : np.ndarray[Any, Any]
        Zeros and ones of the shape (steps, neurons) with at least one entry.
    dt : float
        Length of a step in seconds.

    Returns
    -------
    dict[str, float]
        ``mean_rate`` in hertz over all neurons; ``cv``, the coefficient of variation of the
        intervals, over the neurons with three spikes or more; ``fano``, the Fano factor in windows
        of 50 ms, over the neurons with a spike. The last two are NaN when no neuron has enough.
    """
    trains = spikes.T
    return {
        "mean_rate": float(np.mean(spikes, dtype=np.float64) / dt),
        "cv": _mean([cv_isi(train, dt) for train in trains]),
        "fano": _mean([fano_factor(train, FANO_WINDOW_MS, dt) for train in trains]),
    }
