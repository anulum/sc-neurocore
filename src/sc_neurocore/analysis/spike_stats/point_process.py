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
    """Estimate the conditional intensity in a moving window. Brown et al. 2004.

    The value at a step is the maximum-likelihood rate of a Poisson process: the spikes
    in the window around the step over the time that the window covers. At the ends only
    the part of the window that lies in the train counts.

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
        Intensity in Hz, one value for each step of the train.

    Raises
    ------
    ValueError
        ``window_ms`` or ``dt`` is no usable length of time.
    """
    w = max(1, steps_within(window_ms, dt * 1000))
    total = np.concatenate([[0.0], np.cumsum(binary_train, dtype=np.float64)])
    steps = np.arange(binary_train.size)
    first = np.maximum(steps - w // 2, 0)
    end = np.minimum(steps - w // 2 + w, binary_train.size)
    intensity: np.ndarray[Any, Any] = (total[end] - total[first]) / ((end - first) * dt)
    return intensity


def isi_hazard_function(
    binary_train: np.ndarray[Any, Any], dt: float = 0.001, bins: int = 30
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """ISI hazard function h(t) = f(t) / S(t). Tuckwell 1988.

    Returns (hazard, bin_centers) where hazard is the failure rate at each ISI duration.
    """
    intervals = isi(binary_train, dt)
    if intervals.size < 5:
        return np.array([]), np.array([])
    hist, edges = np.histogram(intervals, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2
    pdf = hist.astype(np.float64) / (intervals.size * (edges[1] - edges[0]))
    survivor = 1.0 - np.cumsum(pdf) * (edges[1] - edges[0])
    survivor = np.clip(survivor, 1e-30, None)
    hazard = pdf / survivor
    return hazard, centers


def isi_survivor_function(
    binary_train: np.ndarray[Any, Any], dt: float = 0.001, bins: int = 30
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """ISI survivor function S(t) = P(ISI > t). Tuckwell 1988.

    Returns (survivor, bin_centers).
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
    """Renewal density h(t) from ISI distribution. Cox 1962.

    Returns (density, bin_centers). Density normalized by mean rate.
    """
    intervals = isi(binary_train, dt)
    if intervals.size < 5:
        return np.array([]), np.array([])
    hist, edges = np.histogram(intervals, bins=bins, density=True)
    centers = (edges[:-1] + edges[1:]) / 2
    mean_rate = 1.0 / intervals.mean() if intervals.mean() > 0 else 1.0
    return hist / mean_rate, centers
