# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Temporal pattern detection: bursts, latency, onset,

"""Temporal pattern detection: bursts, latency, onset, change points."""

from __future__ import annotations

from typing import Any

import numpy as np

from .basic import bin_spike_train, spike_times


def burst_detection(
    binary_train: np.ndarray[Any, Any],
    dt: float = 0.001,
    max_isi_ms: float = 10.0,
    min_spikes: int = 3,
) -> list[tuple[float, float, int]]:
    """Find the bursts: runs of spikes with intervals shorter than a limit.

    Parameters
    ----------
    binary_train : np.ndarray[Any, Any]
        Train with one value per step, above 0 for a spike.
    dt : float, default=0.001
        Length of a step (s).
    max_isi_ms : float, default=10.0
        Limit of the intervals (ms); an interval of just this length ends a burst.
    min_spikes : int, default=3
        Fewest spikes of a burst.

    Returns
    -------
    list[tuple[float, float, int]]
        Times of the first and the last spike (s) and the number of spikes of each burst.
    """
    times = spike_times(binary_train, dt)
    if times.size < min_spikes:
        return []
    # Differences of whole steps: those of the times can fall on either side of the limit.
    intervals_ms = np.diff(spike_times(binary_train, 1.0)) * dt * 1000.0
    short = (intervals_ms < max_isi_ms) & ~np.isclose(intervals_ms, max_isi_ms, rtol=1e-9, atol=0.0)
    bursts = []
    i = 0
    while i < short.size:
        if short[i]:
            start = i
            while i < short.size and short[i]:
                i += 1
            n_spikes = i - start + 1
            if n_spikes >= min_spikes:
                bursts.append((float(times[start]), float(times[i]), n_spikes))
        else:
            i += 1
    return bursts


def first_spike_latency(binary_train: np.ndarray[Any, Any], dt: float = 0.001) -> float:
    """Return the time of the first spike.

    Parameters
    ----------
    binary_train : np.ndarray[Any, Any]
        Train with one value per step, above 0 for a spike.
    dt : float, default=0.001
        Length of a step (s).

    Returns
    -------
    float
        Time from the start of the train (s); NaN without a spike.
    """
    spikes = np.flatnonzero(binary_train > 0)
    return float(spikes[0] * dt) if spikes.size else float("nan")


def response_onset(
    binary_train: np.ndarray[Any, Any],
    baseline_steps: int = 100,
    dt: float = 0.001,
    threshold_sigma: float = 3.0,
) -> float:
    """Find the first step after a baseline whose value exceeds that of the baseline.

    Parameters
    ----------
    binary_train : np.ndarray[Any, Any]
        Train with one value per step.
    baseline_steps : int, default=100
        Number of steps at the start that make the baseline.
    dt : float, default=0.001
        Length of a step (s).
    threshold_sigma : float, default=3.0
        Standard deviations of the baseline above its mean that a step has to exceed.

    Returns
    -------
    float
        Time of the step (s); NaN without one, or when the train ends with the baseline.
    """
    if binary_train.size <= baseline_steps:
        return float("nan")
    baseline_rate = binary_train[:baseline_steps].mean()
    baseline_std = float(binary_train[:baseline_steps].std())
    if baseline_std == 0:
        baseline_std = 1e-10
    threshold = baseline_rate + threshold_sigma * baseline_std
    post = binary_train[baseline_steps:]
    # A value at the limit may lie on either side of it by rounding.
    above = np.where((post > threshold) & ~np.isclose(post, threshold, rtol=1e-9, atol=0.0))[0]
    if above.size == 0:
        return float("nan")
    return float((baseline_steps + above[0]) * dt)


def change_point_detection(
    binary_train: np.ndarray[Any, Any],
    bin_size: int = 50,
    threshold: float = 5.0,
    allowance: float = 0.5,
    baseline_bins: int = 20,
) -> list[int]:
    """Find changes of the firing rate with cumulative sums in both directions (Page, 1954).

    The first bins give the mean ``m`` and the standard deviation ``s`` of the steady spike count.
    For every later count ``x`` the sums ``max(0, up + x - m - allowance * s)`` and
    ``max(0, down + m - allowance * s - x)`` are carried on. One above ``threshold * s`` is a change,
    dated to the bin in which this sum left 0. The bin of the alarm starts the next baseline
    (doi:10.1093/biomet/41.1-2.100; tabular form of the NIST/SEMATECH e-Handbook, section 6.3.2.3).

    Parameters
    ----------
    binary_train : np.ndarray[Any, Any]
        Binary spike train.
    bin_size : int, default=50
        Number of time steps per count bin.
    threshold : float, default=5.0
        Height of the alarm in standard deviations; 4 or 5 is usual.
    allowance : float, default=0.5
        Part of a deviation that does not count, in standard deviations: half of the shift that is
        to be found.
    baseline_bins : int, default=20
        Number of bins of a baseline. A change inside of one is not found, and a short one estimates
        the mean and the deviation roughly, which gives more false alarms.

    Returns
    -------
    list[int]
        First bin of each new rate, in increasing order. After a baseline without any spread every
        other count is a change.

    Raises
    ------
    ValueError
        If the baseline has fewer than two bins or no bin follows it.
    """
    counts = bin_spike_train(binary_train, bin_size).astype(np.float64)
    if baseline_bins < 2 or counts.size <= baseline_bins:
        raise ValueError(
            f"baseline_bins must be at least 2 and below the {counts.size} bins of the train, "
            f"got {baseline_bins}"
        )
    changes: list[int] = []
    start = 0
    while start + baseline_bins < counts.size:
        baseline = counts[start : start + baseline_bins]
        mean, deviation = baseline.mean(), baseline.std(ddof=1)
        up = down = 0.0
        up_from = down_from = start + baseline_bins
        for i in range(start + baseline_bins, counts.size):
            up = max(0.0, up + counts[i] - mean - allowance * deviation)
            down = max(0.0, down + mean - allowance * deviation - counts[i])
            up_from = i + 1 if up == 0.0 else up_from
            down_from = i + 1 if down == 0.0 else down_from
            if max(up, down) > threshold * deviation:
                changes.append(up_from if up > down else down_from)
                break
        start = i
    return changes
