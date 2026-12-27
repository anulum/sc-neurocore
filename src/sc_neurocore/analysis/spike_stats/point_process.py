# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Point process models and hazard functions

"""Point process models and hazard functions."""

from __future__ import annotations

from typing import Any

import numpy as np

from sc_neurocore.utils.steps import steps_within

from .basic import isi


def conditional_intensity(
    binary_train: np.ndarray[Any, Any], dt: float = 0.001, window_ms: float = 50.0
) -> np.ndarray[Any, Any]:
    """Estimate the conditional intensity from the spikes in the time before each step.

    The conditional intensity ``lambda(t | H_t)`` is the probability of a spike at ``t`` per time,
    given the history ``H_t`` of the spikes before ``t`` (Tao, Weber, Arai & Eden 2018, J. Comput.
    Neurosci. 45:147, equation 1, doi:10.1007/s10827-018-0698-4). The simplest estimate takes the
    rate as constant over the last ``window_ms``: the spikes in the window that ends before the
    step over the time that it covers. Neither the spike of the step itself nor later ones count.
    Near the start only the part of the window that lies in the train counts.

    Parameters
    ----------
    binary_train : np.ndarray[Any, Any]
        Binary spike train. It can be shorter than the window.
    dt : float, default=0.001
        Length of one step in seconds.
    window_ms : float, default=50.0
        Width of the window in milliseconds. The whole steps in it count, at least one.

    Returns
    -------
    np.ndarray[Any, Any]
        Intensity in Hz, one value for each step of the train. The first is NaN: nothing is known
        before it.

    Raises
    ------
    ValueError
        If ``window_ms`` or ``dt`` is no usable length of time.
    """
    window = max(1, steps_within(window_ms, dt * 1000))
    total = np.concatenate([[0.0], np.cumsum(binary_train, dtype=np.float64)])
    steps = np.arange(binary_train.size)
    first = np.maximum(steps - window, 0)
    intensity = np.full(steps.size, np.nan)
    np.divide(total[steps] - total[first], (steps - first) * dt, out=intensity, where=steps > 0)
    return intensity


def isi_hazard_function(
    binary_train: np.ndarray[Any, Any], dt: float = 0.001, bins: int = 30
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Estimate the hazard of a spike at each time since the last one.

    ``h(t) = f(t) / S(t)``: the density of the intervals over the share of them that reach ``t``
    (Gerstner, Kistler, Naud & Paninski 2014, Neuronal Dynamics, equation 7.25; Tuckwell 1988).
    In a bin it is the number of intervals that end there over the number that reach its start and
    its width. A Poisson train has a constant hazard, its rate; a bin that is wide against
    ``1 / h`` gives less.

    Parameters
    ----------
    binary_train : np.ndarray[Any, Any]
        Binary spike train.
    dt : float, default=0.001
        Time step (s).
    bins : int, default=30
        Largest number of bins between the shortest and the longest interval. All have the same
        width, a whole number of steps, so there can be fewer.

    Returns
    -------
    tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]
        Hazard (Hz) and the centres of the bins (s); two empty arrays for fewer than five
        intervals. In the last bin every interval that is left ends, so its value is
        ``1 / width`` for any train.

    Raises
    ------
    ValueError
        If ``dt`` is not above zero, ``bins`` is below 1 or the train holds a value that is not
        finite.
    """
    intervals = _intervals_in_steps(binary_train, dt, bins)
    if intervals.size < 5:
        return np.array([]), np.array([])
    shortest = intervals.min()
    width = -(-(intervals.max() - shortest + 1) // bins)
    ending = np.bincount((intervals - shortest) // width)
    reaching = ending[::-1].cumsum()[::-1]
    centers = (shortest + width * np.arange(ending.size) + (width - 1) / 2) * dt
    return ending / (reaching * width * dt), centers


def isi_survivor_function(
    binary_train: np.ndarray[Any, Any], dt: float = 0.001, bins: int = 30
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Estimate the share of intervals that are longer than a time, ``S(t) = P(ISI > t)``.

    The survivor function (Tuckwell 1988) starts at 1 and never rises.

    Parameters
    ----------
    binary_train : np.ndarray[Any, Any]
        Binary spike train.
    dt : float, default=0.001
        Time step (s).
    bins : int, default=30
        Number of equal bins between 0 and the longest interval.

    Returns
    -------
    tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]
        Share at the centre of each bin and the centres (s); two empty arrays for fewer than two
        intervals.

    Raises
    ------
    ValueError
        If ``dt`` is negative or not finite, or the train holds a value that is not finite.
    """
    intervals = isi(binary_train, dt)
    if intervals.size < 2:
        return np.array([]), np.array([])
    sorted_isi = np.sort(intervals)
    n = sorted_isi.size
    edges = np.linspace(0, sorted_isi[-1], bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    survivor = np.array([np.sum(sorted_isi > t) / n for t in centers])
    return survivor, centers


def renewal_density(
    binary_train: np.ndarray[Any, Any], dt: float = 0.001, bins: int = 30
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Estimate the density of any later spike at each time after a spike, over the mean rate.

    The later spike can be the first after it, the second or any other, so the density is the sum
    of the densities of one interval, of two in a row, of three and so on (Gerstner, Kistler, Naud
    & Paninski 2014, Neuronal Dynamics, equation 7.40; Cox 1962). It approaches the mean rate at
    long times. A Poisson train gives 1 at every time.

    Parameters
    ----------
    binary_train : np.ndarray[Any, Any]
        Binary spike train.
    dt : float, default=0.001
        Time step (s).
    bins : int, default=30
        Largest number of bins between the first step and the longest interval. All have the same
        width, a whole number of steps, but the last one ends with the longest interval.

    Returns
    -------
    tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]
        Density without a unit and the centres of the bins (s); two empty arrays for fewer than
        five intervals. A spike counts only at the times that lie inside the recording.

    Raises
    ------
    ValueError
        If ``dt`` is not above zero, ``bins`` is below 1 or the train holds a value that is not
        finite.
    """
    intervals = _intervals_in_steps(binary_train, dt, bins)
    if intervals.size < 5:
        return np.array([]), np.array([])
    times = np.flatnonzero(binary_train > 0)
    longest = int(intervals.max())
    later = np.zeros(longest + 1)
    order, distances = 1, intervals
    while distances.size and distances.min() <= longest:
        later += np.bincount(distances[distances <= longest], minlength=longest + 1)
        order += 1
        distances = times[order:] - times[:-order]
    lags = np.arange(1, longest + 1)
    followed = np.searchsorted(times, binary_train.size - lags)
    starts = np.arange(0, longest, -(-longest // bins))
    density = np.add.reduceat(later[1:], starts) / np.add.reduceat(followed * dt, starts)
    centers = np.add.reduceat(lags * dt, starts) / np.diff(starts, append=longest)
    return density * intervals.mean() * dt, centers


def _intervals_in_steps(
    binary_train: np.ndarray[Any, Any], dt: float, bins: int
) -> np.ndarray[Any, Any]:
    """Return the intervals as whole steps, after a check of the time step and the bins."""
    if not dt > 0 or bins < 1:
        raise ValueError(f"dt must be above 0 and bins at least 1, got {dt!r} and {bins!r}")
    # Whole numbers, because equal intervals in seconds differ in their last digits.
    return isi(binary_train, 1.0).astype(np.int64)
