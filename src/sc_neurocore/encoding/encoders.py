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


def _polarity(
    rises: np.ndarray[Any, Any], fires: np.ndarray[Any, Any], signed: bool
) -> np.ndarray[Any, Any]:
    """Give each spike the sign of its change, or drop the signs."""
    signs = np.where(rises, 1, -1) if signed else 1
    spikes: np.ndarray[Any, Any] = (fires * signs).astype(np.int8)
    return spikes


def _exceeds(values: np.ndarray[Any, Any], threshold: float) -> np.ndarray[Any, Any]:
    """Mark each value that differs from the one of the step before by more than a threshold."""
    before = np.concatenate([values[:1], values[:-1]])
    if values.dtype.kind == "f":
        return np.asarray(np.abs(values - before) > threshold)
    # A difference of two integers can leave their type, but not the unsigned one of 64 bits,
    # whose arithmetic drops the same multiple of 2**64 from both numbers.
    larger, smaller = np.maximum(values, before), np.minimum(values, before)
    change = larger.astype(np.uint64) - smaller.astype(np.uint64)
    return np.asarray(change > np.uint64(min(math.floor(threshold), 2**64 - 1)))


def rate_encode(values: np.ndarray[Any, Any], T: int, seed: int = 42) -> np.ndarray[Any, Any]:
    """Rate coding: spike probability proportional to value.

    Parameters
    ----------
    values : np.ndarray[Any, Any]
        Values of shape (N,), in [0, 1].
    T : int
        Number of timesteps.
    seed : int, default=42
        Start of the random numbers.

    Returns
    -------
    np.ndarray[Any, Any]
        Zeros and ones of shape (T, N).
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
    values : np.ndarray[Any, Any]
        Values of shape (N,), in [0, 1].
    T : int
        Number of timesteps.

    Returns
    -------
    np.ndarray[Any, Any]
        Zeros and ones of shape (T, N).
    """
    T = _positive_integer(T, "T")
    values = _values(values)
    spikes = np.zeros((T, len(values)), dtype=np.int8)
    for i, v in enumerate(values):
        if v > 0:
            t_spike = max(0, int((1.0 - np.clip(v, 0, 1)) * (T - 1)))
            spikes[t_spike, i] = 1
    return spikes


def delta_encode(
    values: np.ndarray[Any, Any], threshold: float = 0.1, *, signed: bool = False
) -> np.ndarray[Any, Any]:
    """Delta coding: spike when a step changes the value by more than the threshold.

    Each step is compared with the one before. A signal that moves less than the threshold in
    every step gives no spike, however far it gets; :func:`sigma_delta_encode` follows it.

    Parameters
    ----------
    values : np.ndarray[Any, Any]
        Signal of shape (T,) or (T, N). Integers of every width are compared exactly.
    threshold : float, default=0.1
        Largest change that gives no spike yet.
    signed : bool, default=False
        Give a spike the sign of its change, 1 for a rise and -1 for a fall, instead of 1.

    Returns
    -------
    np.ndarray[Any, Any]
        The spikes with the shape (T, N), one column for a signal of shape (T,).
    """
    values = _values(values, temporal=True)
    _threshold(threshold)
    if values.ndim == 1:
        values = values[:, np.newaxis]
    before = np.concatenate([values[:1], values[:-1]])
    return _polarity(values > before, _exceeds(values, threshold), signed)


def phase_encode(values: np.ndarray[Any, Any], T: int, n_phases: int = 8) -> np.ndarray[Any, Any]:
    """Phase coding: value encoded as spike phase within oscillation cycle.

    Parameters
    ----------
    values : np.ndarray[Any, Any]
        Values of shape (N,), in [0, 1].
    T : int
        Number of timesteps.
    n_phases : int, default=8
        Number of phase bins per cycle.

    Returns
    -------
    np.ndarray[Any, Any]
        Zeros and ones of shape (T, N).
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
    values : np.ndarray[Any, Any]
        Values of shape (N,), in [0, 1].
    T : int
        Number of timesteps.
    max_burst : int, default=5
        Maximum burst length for value=1.

    Returns
    -------
    np.ndarray[Any, Any]
        Zeros and ones of shape (T, N).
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
    values : np.ndarray[Any, Any]
        Values of shape (N,). A value of zero or less gives no spike.
    T : int
        Number of timesteps.

    Returns
    -------
    np.ndarray[Any, Any]
        Zeros and ones of shape (T, N).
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
    values: np.ndarray[Any, Any], threshold: float = 0.1, *, signed: bool = False
) -> np.ndarray[Any, Any]:
    """Sigma-delta coding: spike when the signal has left what the spikes have sent.

    The receiver adds the threshold for each rise and takes it away for each fall, beginning with
    zero. The encoder keeps the same sum and gives a spike as soon as the signal is a threshold
    away from it. So ``threshold * np.cumsum(spikes, axis=0)`` of the signed spikes stays less than
    a threshold from the signal while this moves by at most a threshold in a step. After a larger
    jump, or a start far from zero, each step makes up for one threshold.

    Parameters
    ----------
    values : np.ndarray[Any, Any]
        Signal of shape (T,) or (T, N).
    threshold : float, default=0.1
        Change that one spike stands for.
    signed : bool, default=False
        Give a spike the sign of its change, 1 for a rise and -1 for a fall, instead of 1. Without
        the signs the signal cannot be computed from the spikes.

    Returns
    -------
    np.ndarray[Any, Any]
        The spikes with the shape (T, N), one column for a signal of shape (T,).
    """
    values = _values(values, temporal=True)
    _threshold(threshold)
    if values.ndim == 1:
        values = values[:, np.newaxis]
    rises = np.zeros(values.shape, dtype=bool)
    fires = np.zeros(values.shape, dtype=bool)
    sent = np.zeros(values.shape[1])
    for step, thresholds in enumerate(values / threshold):
        error = thresholds - sent
        rises[step] = error > 0
        fires[step] = np.abs(error) >= 1
        sent += np.sign(error) * fires[step]
    return _polarity(rises, fires, signed)
