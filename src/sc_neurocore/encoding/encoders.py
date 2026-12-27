# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Complete spike encoding zoo

"""7 spike encoding schemes: rate, latency, delta, phase, burst, rank-order, sigma-delta.

Static inputs are finite real vectors; temporal inputs are finite vectors or
time-by-channel matrices. Horizons, burst lengths and phase counts are positive
integers; error thresholds are positive and finite. Temporal vectors retain the
existing column-shaped output contract. Nonpositive burst inputs are silent.
"""

from __future__ import annotations

from typing import Any
from numbers import Integral
import math
import numpy as np


def _positive_integer(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _values(values: np.ndarray[Any, Any], *, temporal: bool = False) -> np.ndarray[Any, Any]:
    array = np.asarray(values)
    if array.ndim not in ((1, 2) if temporal else (1,)):
        raise ValueError("values have an unsupported rank")
    if array.dtype.kind not in "buif" or not np.all(np.isfinite(array)):
        raise ValueError("values must be finite real numbers")
    if temporal and array.shape[0] == 0:
        raise ValueError("T must be positive")
    return array


def _threshold(threshold: float) -> None:
    if not math.isfinite(threshold) or threshold <= 0:
        raise ValueError("threshold must be positive and finite")


def _exceeds(values: np.ndarray[Any, Any], threshold: float) -> np.ndarray[Any, Any]:
    """Mark each value that differs from the one of the step before by more than a threshold."""
    before = np.concatenate([values[:1], values[:-1]])
    marks: np.ndarray[Any, Any]
    if values.dtype.kind == "f":
        marks = np.abs(values - before) > threshold
        return marks
    # A difference of two integers can leave their type, but not the unsigned one of 64 bits,
    # whose arithmetic drops the same multiple of 2**64 from both numbers.
    larger, smaller = np.maximum(values, before), np.minimum(values, before)
    change = larger.astype(np.uint64) - smaller.astype(np.uint64)
    marks = change > np.uint64(min(math.floor(threshold), 2**64 - 1))
    return marks


def rate_encode(values: np.ndarray[Any, Any], T: int, seed: int = 42) -> np.ndarray[Any, Any]:
    """Rate coding: spike probability proportional to value.

    Parameters
    ----------
    values : ndarray of shape (N,)
        Input values in [0, 1].
    T : int
        Number of timesteps.
    seed : int

    Returns
    -------
    ndarray of shape (T, N), binary
    """
    T = _positive_integer(T, "T")
    values = _values(values)
    rng = np.random.RandomState(seed)
    rates = np.clip(values, 0, 1)
    return np.asarray((rng.random((T, len(rates))) < rates[np.newaxis, :]).astype(np.int8))


def latency_encode(values: np.ndarray[Any, Any], T: int) -> np.ndarray[Any, Any]:
    """Latency (Time-to-First-Spike) coding: higher value = earlier spike.

    Parameters
    ----------
    values : ndarray of shape (N,)
        Input values in [0, 1].
    T : int

    Returns
    -------
    ndarray of shape (T, N), binary
    """
    T = _positive_integer(T, "T")
    values = _values(values)
    spikes = np.zeros((T, len(values)), dtype=np.int8)
    for i, v in enumerate(values):
        if v > 0:
            t_spike = max(0, int((1.0 - np.clip(v, 0, 1)) * (T - 1)))
            spikes[t_spike, i] = 1
    return spikes


def delta_encode(values: np.ndarray[Any, Any], threshold: float = 0.1) -> np.ndarray[Any, Any]:
    """Delta coding: spike when change exceeds threshold.

    Parameters
    ----------
    values : ndarray of shape (T,) or (T, N)
        Time-varying input signal. Integers of every width are compared exactly.
    threshold : float

    Returns
    -------
    ndarray of shape (T, N), binary
        Vector inputs retain the existing (T, 1) column output.
    """
    values = _values(values, temporal=True)
    _threshold(threshold)
    if values.ndim == 1:
        values = values[:, np.newaxis]
    spikes: np.ndarray[Any, Any] = _exceeds(values, threshold).astype(np.int8)
    return spikes


def phase_encode(values: np.ndarray[Any, Any], T: int, n_phases: int = 8) -> np.ndarray[Any, Any]:
    """Phase coding: value encoded as spike phase within oscillation cycle.

    Parameters
    ----------
    values : ndarray of shape (N,)
        Input values in [0, 1].
    T : int
    n_phases : int
        Number of phase bins per cycle.

    Returns
    -------
    ndarray of shape (T, N), binary
    """
    n_phases = _positive_integer(n_phases, "n_phases")
    T = _positive_integer(T, "T")
    values = _values(values)
    spikes = np.zeros((T, len(values)), dtype=np.int8)
    for i, v in enumerate(values):
        phase = int(np.clip(v, 0, 1) * (n_phases - 1))
        for t in range(phase, T, n_phases):
            spikes[t, i] = 1
    return spikes


def burst_encode(values: np.ndarray[Any, Any], T: int, max_burst: int = 5) -> np.ndarray[Any, Any]:
    """Burst coding: value encoded as burst length (consecutive spikes).

    Parameters
    ----------
    values : ndarray of shape (N,)
        Input values in [0, 1].
    T : int
    max_burst : int
        Maximum burst length for value=1.

    Returns
    -------
    ndarray of shape (T, N), binary
    """
    max_burst = _positive_integer(max_burst, "max_burst")
    T = _positive_integer(T, "T")
    values = _values(values)
    spikes = np.zeros((T, len(values)), dtype=np.int8)
    for i, v in enumerate(values):
        if v <= 0:
            continue
        burst_len = max(1, int(np.clip(v, 0, 1) * max_burst))
        for t in range(min(burst_len, T)):
            spikes[t, i] = 1
    return spikes


def rank_order_encode(values: np.ndarray[Any, Any], T: int) -> np.ndarray[Any, Any]:
    """Rank-order coding: neurons fire in order of decreasing value.

    Parameters
    ----------
    values : ndarray of shape (N,)
    T : int

    Returns
    -------
    ndarray of shape (T, N), binary
    """
    T = _positive_integer(T, "T")
    values = _values(values)
    N = len(values)
    spikes = np.zeros((T, N), dtype=np.int8)
    # Highest first. The complement of an integer falls as the integer rises, and unlike the
    # negative it always fits the type: that of an unsigned zero is zero, the smallest.
    order = np.argsort(-values if values.dtype.kind == "f" else ~values)
    for rank, neuron_idx in enumerate(order):
        t = min(rank, T - 1)
        if values[neuron_idx] > 0:
            spikes[t, neuron_idx] = 1
    return spikes


def sigma_delta_encode(
    values: np.ndarray[Any, Any], threshold: float = 0.1
) -> np.ndarray[Any, Any]:
    """Sigma-delta coding: integrate error, spike when threshold exceeded.

    Parameters
    ----------
    values : ndarray of shape (T,) or (T, N)
        Time-varying signal.
    threshold : float

    Returns
    -------
    ndarray of shape (T, N), binary
        Vector inputs retain the existing (T, 1) column output.
    """
    values = _values(values, temporal=True)
    _threshold(threshold)
    if values.ndim == 1:
        values = values[:, np.newaxis]
    T, N = values.shape
    spikes = np.zeros((T, N), dtype=np.int8)
    integrator = np.zeros(N)
    reconstructed = np.zeros(N)

    for t in range(T):
        error = values[t] - reconstructed
        integrator += error
        fire = np.abs(integrator) >= threshold
        spikes[t] = fire.astype(np.int8)
        reconstructed += np.sign(integrator) * fire * threshold
        integrator -= np.sign(integrator) * fire * threshold

    return spikes
