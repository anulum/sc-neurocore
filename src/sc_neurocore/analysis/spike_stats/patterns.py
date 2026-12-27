# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Spike directionality, ordering, and higher-order patterns

"""Spike directionality, ordering, and higher-order patterns."""

from __future__ import annotations

from typing import Any

import numpy as np

from .distance import _coincident, _in_window


def _lead(own: np.ndarray[Any, Any], other: np.ndarray[Any, Any], length: float) -> float:
    """Count the coincidences in which a sorted train comes first, minus those in which it is last."""
    if own.size == 0 or other.size == 0:
        return 0.0
    nearest = other[np.searchsorted((other[1:] + other[:-1]) / 2.0, own)]
    return float(np.sign(nearest - own)[_coincident(own, other, length)].sum())


def spike_directionality(
    times_a: np.ndarray[Any, Any],
    times_b: np.ndarray[Any, Any],
    t_start: float = 0.0,
    t_end: float = 1.0,
) -> float:
    """Compute how far the first train leads the second one (Kreuz et al., 2017).

    Two spikes coincide when they are closer than half of the shortest interval next to them, as in
    `spike_sync`. A spike of A counts 1 when it comes before its partner in B, -1 when it comes
    after it, and 0 at the same time or without a partner: equation 7 of
    doi:10.1088/1367-2630/aa68c3. The mean is over the spikes of A, as in the authors' PySpike.

    Parameters
    ----------
    times_a : np.ndarray[Any, Any]
        Spike times of the first train (s).
    times_b : np.ndarray[Any, Any]
        Spike times of the second train (s).
    t_start : float, default=0.0
        Start of the recording (s); earlier spikes are left out.
    t_end : float, default=1.0
        End of the recording (s); later spikes are left out.

    Returns
    -------
    float
        Between -1 and 1, above 0 when A leads; 0 when a train has no spike.

    Raises
    ------
    ValueError
        If the recording does not end after its start or a spike time is not finite.
    """
    a, b = (_in_window(times, t_start, t_end) for times in (times_a, times_b))
    return _lead(a, b, t_end - t_start) / max(a.size, 1)


def spike_train_order(
    times_list: list[np.ndarray[Any, Any]], t_start: float = 0.0, t_end: float = 1.0
) -> np.ndarray[Any, Any]:
    """Compute the Spike Train Order of all pairs of trains (Kreuz et al., 2017).

    For the trains ``n`` and ``m`` it is the mean over the spikes of both, where the two spikes of a
    coincidence count 1 when that of ``n`` comes first and -1 when it comes last: equations 9 to 11
    of doi:10.1088/1367-2630/aa68c3. For trains with the same number of spikes it is equal to
    `spike_directionality`.

    Parameters
    ----------
    times_list : list[np.ndarray[Any, Any]]
        Spike times of each train (s).
    t_start : float, default=0.0
        Start of the recording (s); earlier spikes are left out.
    t_end : float, default=1.0
        End of the recording (s); later spikes are left out.

    Returns
    -------
    np.ndarray[Any, Any]
        One row and one column per train, values between -1 and 1. Row ``n``, column ``m`` is above 0
        when ``n`` leads ``m``, and column ``n``, row ``m`` has the opposite sign.

    Raises
    ------
    ValueError
        If the recording does not end after its start or a spike time is not finite.
    """
    trains = [_in_window(times, t_start, t_end) for times in times_list]
    order = np.zeros((len(trains), len(trains)))
    for n, first in enumerate(trains):
        for m, second in enumerate(trains[:n]):
            leads = _lead(first, second, t_end - t_start)
            order[n, m] = 2.0 * leads / max(first.size + second.size, 1)
    return order - order.T


def cubic_higher_order(
    binary_train: np.ndarray[Any, Any], dt: float = 0.001, max_lag: int = 20
) -> np.ndarray[Any, Any]:
    """Compute the third-order cumulant of a train.

    ``C(j, k)`` is the mean of ``x(t) * x(t + j) * x(t + k)`` over the steps ``t`` for which all three
    exist, with ``x`` the train without its mean. Its two-dimensional Fourier transform is the
    bispectrum (Nikias and Mendel, 1993, doi:10.1109/79.221324), which is not computed here.

    Parameters
    ----------
    binary_train : np.ndarray[Any, Any]
        Binary spike train.
    dt : float, default=0.001
        Not used: the lags are numbers of steps.
    max_lag : int, default=20
        Number of lags; they run from 0 to ``max_lag - 1``.

    Returns
    -------
    np.ndarray[Any, Any]
        Symmetric matrix with ``C(j, k)`` in row ``j`` and column ``k``; 0 for a lag that the train
        does not reach.
    """
    x = binary_train.astype(np.float64) - binary_train.mean()
    n = x.size
    c3 = np.zeros((max_lag, max_lag))
    for t1 in range(max_lag):
        for t2 in range(max_lag):
            valid_n = n - max(t1, t2)
            if valid_n <= 0:
                continue
            c3[t1, t2] = np.sum(x[:valid_n] * x[t1 : t1 + valid_n] * x[t2 : t2 + valid_n]) / valid_n
    return c3
