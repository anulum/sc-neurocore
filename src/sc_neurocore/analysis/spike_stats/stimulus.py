# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Spike-triggered analysis and receptive field estimation

"""What drives a neuron: spike-triggered stimuli, spatial information, place fields, tuning."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def _spike_triggered_windows(
    stimulus: np.ndarray[Any, Any], binary_train: np.ndarray[Any, Any], window_steps: int
) -> np.ndarray[Any, Any]:
    """Return the stimulus before each spike, one row for a spike with a whole window before it."""
    if window_steps < 1:
        raise ValueError(f"window_steps must be at least 1, got {window_steps}")
    steps = min(stimulus.size, binary_train.size)
    spikes = np.flatnonzero(binary_train[:steps] > 0)
    first = spikes[spikes >= window_steps] - window_steps
    samples = np.asarray(stimulus, dtype=np.float64)
    return np.asarray(samples[first[:, np.newaxis] + np.arange(window_steps)])


def spike_triggered_average(
    stimulus: np.ndarray[Any, Any], binary_train: np.ndarray[Any, Any], window_steps: int = 50
) -> np.ndarray[Any, Any]:
    """Average the stimulus before the spikes (STA).

    Parameters
    ----------
    stimulus : np.ndarray[Any, Any]
        One stimulus value for each step.
    binary_train : np.ndarray[Any, Any]
        Binary spike train. The shorter of both sets the length.
    window_steps : int, default=50
        Steps before a spike that are averaged. The step of the spike itself does not count, and
        neither does a spike with fewer steps before it.

    Returns
    -------
    np.ndarray[Any, Any]
        ``window_steps`` averages; the last belongs to the step before the spike. NaN when no spike
        has a whole window before it.

    Raises
    ------
    ValueError
        If ``window_steps`` is below 1.
    """
    windows = _spike_triggered_windows(stimulus, binary_train, window_steps)
    if len(windows) == 0:
        return np.full(window_steps, np.nan)
    return np.asarray(windows.mean(axis=0))


def spike_triggered_covariance(
    stimulus: np.ndarray[Any, Any], binary_train: np.ndarray[Any, Any], window_steps: int = 50
) -> np.ndarray[Any, Any]:
    """Compute the covariance of the stimulus before the spikes (STC).

    Its axes with a larger or smaller variance than those of the whole stimulus are the ones to
    which the neuron responds (Schwartz, Pillow, Rust & Simoncelli 2006, J. Vision 6:13,
    doi:10.1167/6.4.13). The average is taken off, and the sum is divided by the number of spikes
    minus 1.

    Parameters
    ----------
    stimulus : np.ndarray[Any, Any]
        One stimulus value for each step.
    binary_train : np.ndarray[Any, Any]
        Binary spike train. The shorter of both sets the length.
    window_steps : int, default=50
        Steps before a spike, as in :func:`spike_triggered_average`.

    Returns
    -------
    np.ndarray[Any, Any]
        Symmetric matrix with ``window_steps`` rows; NaN when fewer than two spikes have a whole
        window before them.

    Raises
    ------
    ValueError
        If ``window_steps`` is below 1.
    """
    windows = _spike_triggered_windows(stimulus, binary_train, window_steps)
    if len(windows) < 2:
        return np.full((window_steps, window_steps), np.nan)
    centred = windows - windows.mean(axis=0)
    return np.asarray(centred.T @ centred / (len(windows) - 1))


def _rates_by_value(
    binary_train: np.ndarray[Any, Any], values: np.ndarray[Any, Any], n_bins: int, dt: float
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Return the edges of equal bins between the lowest and highest value, steps and rates.

    The rate of a bin that no step falls into is NaN. All three are empty without a finite value.
    """
    if n_bins < 1:
        raise ValueError(f"n_bins must be at least 1, got {n_bins}")
    if not (dt > 0 and math.isfinite(dt)):
        raise ValueError(f"dt must be above 0 and finite, got {dt}")
    steps = min(binary_train.size, values.size)
    known = np.isfinite(values[:steps])
    at = np.asarray(values[:steps], dtype=np.float64)[known]
    spikes = np.asarray(binary_train[:steps], dtype=np.float64)[known]
    if at.size == 0:
        return np.empty(0), np.empty(0), np.empty(0)
    low = at.min()
    width = (at.max() - low) / n_bins
    index = np.zeros(at.size, dtype=np.intp)
    if width > 0:
        index = np.minimum(((at - low) / width).astype(np.intp), n_bins - 1)
    visits = np.bincount(index, minlength=n_bins)
    counts = np.bincount(index, weights=spikes, minlength=n_bins)
    rates = np.full(n_bins, np.nan)
    np.divide(counts, visits * dt, out=rates, where=visits > 0)
    return low + width * np.arange(n_bins + 1), visits, rates


def spatial_information(
    binary_train: np.ndarray[Any, Any],
    positions: np.ndarray[Any, Any],
    n_bins: int = 20,
    dt: float = 0.001,
) -> float:
    """Compute how many bits a spike tells about the position.

    ``sum(p_i * r_i / r * log2(r_i / r))`` over the bins, with the share ``p_i`` of the steps in
    bin ``i``, the rate ``r_i`` there and the mean rate ``r`` (Skaggs, McNaughton, Gothard & Markus
    1993, Advances in Neural Information Processing Systems 5). It is 0 for a rate that is the same
    everywhere. With few spikes the rates vary by chance, which makes the value too large.

    Parameters
    ----------
    binary_train : np.ndarray[Any, Any]
        Binary spike train.
    positions : np.ndarray[Any, Any]
        Position at each step. The shorter of both sets the length, and steps without a finite
        position are left out.
    n_bins : int, default=20
        Number of equal bins between the lowest and the highest position.
    dt : float, default=0.001
        Length of one step in seconds. The value does not depend on it.

    Returns
    -------
    float
        Information in bits per spike; NaN without a spike.

    Raises
    ------
    ValueError
        If ``n_bins`` is below 1 or ``dt`` is no usable length of time.
    """
    _, visits, rates = _rates_by_value(binary_train, positions, n_bins, dt)
    visited = visits > 0
    share, rate = visits[visited] / max(visits.sum(), 1), rates[visited]
    mean_rate = float(share @ rate)
    if not mean_rate > 0:
        return math.nan
    relative = rate[rate > 0] / mean_rate
    return max(0.0, float(np.sum(share[rate > 0] * relative * np.log2(relative))))


def place_field_detection(
    binary_train: np.ndarray[Any, Any],
    positions: np.ndarray[Any, Any],
    n_bins: int = 50,
    threshold_std: float = 2.0,
    dt: float = 0.001,
) -> list[tuple[float, float]]:
    """Find the stretches of a track where a neuron fires more than elsewhere.

    A field is a run of neighbouring bins whose rate exceeds the mean rate of the visited bins by
    more than ``threshold_std`` standard deviations. Neurons with such fields are the place cells of
    O'Keefe & Dostrovsky (1971, doi:10.1016/0006-8993(71)90358-1); the rule is one of this library,
    without smoothing and without a test against chance.

    Parameters
    ----------
    binary_train : np.ndarray[Any, Any]
        Binary spike train.
    positions : np.ndarray[Any, Any]
        Position at each step. The shorter of both sets the length, and steps without a finite
        position are left out.
    n_bins : int, default=50
        Number of equal bins between the lowest and the highest position.
    threshold_std : float, default=2.0
        Standard deviations above the mean rate that a field has to exceed.
    dt : float, default=0.001
        Length of one step in seconds.

    Returns
    -------
    list[tuple[float, float]]
        Position of the start and the end of each field. A bin that was never visited ends one.

    Raises
    ------
    ValueError
        If ``n_bins`` is below 1 or ``dt`` is no usable length of time.
    """
    edges, _, rates = _rates_by_value(binary_train, positions, n_bins, dt)
    if rates.size == 0:
        return []
    threshold = np.nanmean(rates) + threshold_std * np.nanstd(rates)
    inside = np.concatenate([[False], rates > threshold, [False]]).astype(np.int8)
    change = np.diff(inside)
    starts, ends = np.flatnonzero(change == 1), np.flatnonzero(change == -1)
    return [(float(edges[a]), float(edges[b])) for a, b in zip(starts, ends, strict=True)]


def tuning_curve(
    binary_train: np.ndarray[Any, Any],
    stimulus_values: np.ndarray[Any, Any],
    n_bins: int = 20,
    dt: float = 0.001,
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Compute the mean firing rate for each stimulus value (Dayan & Abbott 2001, section 1.2).

    Parameters
    ----------
    binary_train : np.ndarray[Any, Any]
        Binary spike train.
    stimulus_values : np.ndarray[Any, Any]
        Stimulus value at each step. The shorter of both sets the length, and steps without a
        finite value are left out.
    n_bins : int, default=20
        Number of equal bins between the lowest and the highest value.
    dt : float, default=0.001
        Length of one step in seconds.

    Returns
    -------
    tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]
        Rate (Hz) in each bin, NaN where no step falls into it, and the centres of the bins. Both
        are empty without a finite value.

    Raises
    ------
    ValueError
        If ``n_bins`` is below 1 or ``dt`` is no usable length of time.
    """
    edges, _, rates = _rates_by_value(binary_train, stimulus_values, n_bins, dt)
    return rates, (edges[:-1] + edges[1:]) / 2
