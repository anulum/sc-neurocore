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


def instantaneous_rate(
    binary_train: np.ndarray[Any, Any],
    dt: float = 0.001,
    kernel: str = "gaussian",
    sigma_ms: float = 10.0,
) -> np.ndarray[Any, Any]:
    """Instantaneous firing rate via kernel convolution (Hz).

    Kernels: 'gaussian', 'exponential', 'rectangular'.
    """
    n = binary_train.size
    sigma_steps = max(1, steps_within(sigma_ms, dt * 1000))
    if kernel == "gaussian":
        hw = 3 * sigma_steps
        x = np.arange(-hw, hw + 1, dtype=np.float64)
        k = np.exp(-0.5 * (x / sigma_steps) ** 2)
    elif kernel == "exponential":
        hw = 5 * sigma_steps
        x = np.arange(0, hw, dtype=np.float64)
        k = np.exp(-x / sigma_steps)
    elif kernel == "rectangular":
        hw = sigma_steps
        k = np.ones(2 * hw + 1, dtype=np.float64)
    else:
        raise ValueError(f"Unknown kernel: {kernel}")
    k /= k.sum() * dt
    return np.convolve(binary_train.astype(np.float64), k, mode="same")


def population_rate(
    trains: list[np.ndarray[Any, Any]], dt: float = 0.001, sigma_ms: float = 10.0
) -> np.ndarray[Any, Any]:
    """Population-level instantaneous firing rate (Hz).

    Sums all trains then applies Gaussian kernel smoothing.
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
