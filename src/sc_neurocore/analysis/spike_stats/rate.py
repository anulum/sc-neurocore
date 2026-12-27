# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Instantaneous and population firing rate estimation

"""Instantaneous and population firing rate estimation."""

from __future__ import annotations

from typing import Any

import numpy as np

from sc_neurocore.utils.steps import steps_within


def smoothed(
    train: np.ndarray[Any, Any], kernel: np.ndarray[Any, Any], origin: int
) -> np.ndarray[Any, Any]:
    """Convolve a train with a kernel and keep one value for each step of the train.

    Parameters
    ----------
    train : np.ndarray[Any, Any]
        Spike train, one sample per step. It can be shorter than the kernel.
    kernel : np.ndarray[Any, Any]
        Answer to one spike, one sample per step.
    origin : int
        Index of the kernel's sample at the time of the spike.

    Returns
    -------
    np.ndarray[Any, Any]
        Smoothed train of the same length.
    """
    if train.size == 0:
        return np.zeros(0)
    return np.convolve(train.astype(np.float64), kernel)[origin : origin + train.size]


def instantaneous_rate(
    binary_train: np.ndarray[Any, Any],
    dt: float = 0.001,
    kernel: str = "gaussian",
    sigma_ms: float = 10.0,
) -> np.ndarray[Any, Any]:
    """Estimate the firing rate at each step by smoothing the train.

    Parameters
    ----------
    binary_train : np.ndarray[Any, Any]
        Binary spike train.
    dt : float, default=0.001
        Length of one step in seconds.
    kernel : str, default='gaussian'
        ``'gaussian'`` and ``'rectangular'`` lie symmetrically around a spike.
        ``'exponential'`` begins at the spike and decays after it, so its rate depends
        on past spikes only.
    sigma_ms : float, default=10.0
        Standard deviation, half width or time constant of the kernel in milliseconds.
        The whole steps in it count, at least one.

    Returns
    -------
    np.ndarray[Any, Any]
        Rate in Hz, one value for each step of the train. The area of each spike is one.
        Near the ends a part of it lies outside the train.

    Raises
    ------
    ValueError
        The kernel is unknown, or ``sigma_ms`` or ``dt`` is no usable length of time.
    """
    sigma_steps = max(1, steps_within(sigma_ms, dt * 1000))
    if kernel == "gaussian":
        origin = hw = 3 * sigma_steps
        x = np.arange(-hw, hw + 1, dtype=np.float64)
        k = np.exp(-0.5 * (x / sigma_steps) ** 2)
    elif kernel == "exponential":
        origin, hw = 0, 5 * sigma_steps
        x = np.arange(0, hw, dtype=np.float64)
        k = np.exp(-x / sigma_steps)
    elif kernel == "rectangular":
        origin = hw = sigma_steps
        k = np.ones(2 * hw + 1, dtype=np.float64)
    else:
        raise ValueError(f"Unknown kernel: {kernel}")
    k /= k.sum() * dt
    return smoothed(binary_train, k, origin)


def population_rate(
    trains: list[np.ndarray[Any, Any]], dt: float = 0.001, sigma_ms: float = 10.0
) -> np.ndarray[Any, Any]:
    """Compute the summed firing rate of a population from spikes smoothed with a Gaussian.

    Parameters
    ----------
    trains : list[np.ndarray[Any, Any]]
        One binary train per neuron. The shortest sets the length of the result.
    dt : float, default=0.001
        Length of a step (s).
    sigma_ms : float, default=10.0
        Standard deviation of the Gaussian (ms).

    Returns
    -------
    np.ndarray[Any, Any]
        Spikes of all neurons per second at every step (Hz), a sum and not a mean over the
        neurons. It is empty without trains.
    """
    if not trains:
        return np.array([])
    min_len = min(t.size for t in trains)
    total = np.zeros(min_len, dtype=np.float64)
    for t in trains:
        total += t[:min_len].astype(np.float64)
    return instantaneous_rate(total, dt=dt, kernel="gaussian", sigma_ms=sigma_ms)


def psth(
    trials: list[np.ndarray[Any, Any]], bin_ms: float = 10.0, dt: float = 0.001
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Average the firing rate over trials in time bins (peri-stimulus time histogram).

    Parameters
    ----------
    trials : list[np.ndarray[Any, Any]]
        Binary spike trains that start at the same event. They can differ in length.
    bin_ms : float, default=10.0
        Width of a bin in milliseconds. The whole steps in it make the bin, at least one:
        2.5 ms at steps of 1 ms make bins of 2 ms.
    dt : float, default=0.001
        Length of one step in seconds.

    Returns
    -------
    rates : np.ndarray[Any, Any]
        Mean rate in Hz in each bin, over the trials that last to the end of that bin.
    centers : np.ndarray[Any, Any]
        Centre of each bin in milliseconds. Both the rates and the centres follow the
        width that the bins really have.

    Raises
    ------
    ValueError
        ``bin_ms`` or ``dt`` is no usable length of time.
    """
    bin_steps = max(1, steps_within(bin_ms, dt * 1000))
    n_bins = max((t.size // bin_steps for t in trials), default=0)
    counts, covering = np.zeros(n_bins), np.zeros(n_bins)
    for trial in trials:
        whole = trial.size // bin_steps
        counts[:whole] += trial[: whole * bin_steps].reshape(whole, bin_steps).sum(axis=1)
        covering[:whole] += 1
    centers = (np.arange(n_bins) + 0.5) * bin_steps * dt * 1000
    return counts / (covering * bin_steps * dt), centers
