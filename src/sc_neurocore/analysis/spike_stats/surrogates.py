# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Surrogate spike train generation for significance testing

"""Surrogate spike train generation for significance testing."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from scipy.ndimage import gaussian_filter

from sc_neurocore.utils.steps import steps_within

#: Longest interval in the joint histogram and width of its smoothing (Louis et al. 2010).
_LONGEST_INTERVAL_MS, _SMOOTHING_MS = 100.0, 3.0


def surrogate_isi_shuffle(
    binary_train: np.ndarray[Any, Any], seed: int = 0
) -> np.ndarray[Any, Any]:
    """Put the intervals between the spikes into a random order.

    The spike count, the first and the last spike and the distribution of the intervals stay; the
    order of the intervals is lost.

    Parameters
    ----------
    binary_train : np.ndarray[Any, Any]
        Binary spike train.
    seed : int, default=0
        Seed of the random order.

    Returns
    -------
    np.ndarray[Any, Any]
        Surrogate of the same length; a copy of the train for fewer than three spikes.
    """
    intervals = np.diff(np.where(binary_train > 0)[0])
    if intervals.size < 2:
        return binary_train.copy()
    rng = np.random.default_rng(seed)
    rng.shuffle(intervals)
    out = np.zeros_like(binary_train)
    idx = np.where(binary_train > 0)[0][0]
    out[idx] = 1
    for gap in intervals:
        idx += gap
        if idx < out.size:
            out[idx] = 1
    return out


def surrogate_dither(
    binary_train: np.ndarray[Any, Any], dither_ms: float = 5.0, dt: float = 0.001, seed: int = 0
) -> np.ndarray[Any, Any]:
    """Move every spike by a random time of its own.

    The whole steps from ``-dither_ms`` to ``dither_ms`` are equally likely. A spike that would
    leave the train stays at its end, and spikes that meet in one step become one.

    Parameters
    ----------
    binary_train : np.ndarray[Any, Any]
        Binary spike train.
    dither_ms : float, default=5.0
        Longest move to either side (ms).
    dt : float, default=0.001
        Time step (s).
    seed : int, default=0
        Seed of the moves.

    Returns
    -------
    np.ndarray[Any, Any]
        Surrogate of the same length.

    Raises
    ------
    ValueError
        If ``dither_ms`` or ``dt`` is no usable length of time.
    """
    rng = np.random.default_rng(seed)
    dither_steps = steps_within(dither_ms, dt * 1000)
    times = np.flatnonzero(binary_train > 0)
    moved = times + rng.integers(-dither_steps, dither_steps + 1, size=times.size)
    out = np.zeros_like(binary_train)
    out[np.clip(moved, 0, out.size - 1)] = 1
    return out


def surrogate_trial_shuffle(
    trains: list[np.ndarray[Any, Any]], seed: int = 0
) -> list[np.ndarray[Any, Any]]:
    """Put the trials of a neuron into a random order.

    Which trial of one neuron was recorded with which trial of another is lost; every train stays
    as it is.

    Parameters
    ----------
    trains : list[np.ndarray[Any, Any]]
        One spike train per trial.
    seed : int, default=0
        Seed of the random order.

    Returns
    -------
    list[np.ndarray[Any, Any]]
        The same trains in another order.
    """
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(trains))
    return [trains[i] for i in idx]


def homogeneous_poisson(
    rate_hz: float, duration_s: float, dt: float = 0.001, seed: int = 0
) -> np.ndarray[Any, Any]:
    """Generate a Poisson spike train with a constant rate.

    Every step holds a spike with the probability ``rate_hz * dt``, independently of the others
    (Heeger 2000), which approaches a Poisson process when that probability is small.

    Parameters
    ----------
    rate_hz : float
        Rate (Hz).
    duration_s : float
        Length of the train (s).
    dt : float, default=0.001
        Time step (s).
    seed : int, default=0
        Seed of the draws.

    Returns
    -------
    np.ndarray[Any, Any]
        Train of 0 and 1, one value for each whole step.

    Raises
    ------
    ValueError
        If ``duration_s`` or ``dt`` is no usable length of time.
    """
    rng = np.random.default_rng(seed)
    n = steps_within(duration_s, dt)
    return (rng.random(n) < rate_hz * dt).astype(np.float64)


def inhomogeneous_poisson(
    rate_func: Callable[[float], float], duration_s: float, dt: float = 0.001, seed: int = 0
) -> np.ndarray[Any, Any]:
    """Generate a Poisson spike train with a rate that changes in time.

    Spikes at the highest rate are kept with the probability of the rate at their time over the
    highest rate (thinning, Lewis & Shedler 1979).

    Parameters
    ----------
    rate_func : Callable[[float], float]
        Rate (Hz) at a time (s) from the start.
    duration_s : float
        Length of the train (s).
    dt : float, default=0.001
        Time step (s).
    seed : int, default=0
        Seed of the draws.

    Returns
    -------
    np.ndarray[Any, Any]
        Train of 0 and 1, one value for each whole step; silent where the rate is not above zero.

    Raises
    ------
    ValueError
        If ``duration_s`` or ``dt`` is no usable length of time.
    """
    rng = np.random.default_rng(seed)
    n = steps_within(duration_s, dt)
    t = np.arange(n) * dt
    rates = np.array([rate_func(ti) for ti in t])
    max_rate = rates.max(initial=0.0)
    if max_rate <= 0:
        return np.zeros(n)
    candidate = rng.random(n) < max_rate * dt
    accept = rng.random(n) < rates / max(max_rate, 1e-30)
    result: np.ndarray[Any, Any] = (candidate & accept).astype(np.float64)
    return result


def gamma_process(
    rate_hz: float, shape: float, duration_s: float, dt: float = 0.001, seed: int = 0
) -> np.ndarray[Any, Any]:
    """Generate a spike train whose intervals are drawn from a gamma distribution.

    The intervals are independent with the mean ``1 / rate_hz`` and the coefficient of variation
    ``1 / sqrt(shape)`` (Kuffler et al. 1957): a shape of 1 is a Poisson process, a larger one is
    more regular and a smaller one burstier. Spikes that fall into one step become one.

    Parameters
    ----------
    rate_hz : float
        Rate (Hz); the train is silent when it is not above zero.
    shape : float
        Shape of the gamma distribution, above zero.
    duration_s : float
        Length of the train (s).
    dt : float, default=0.001
        Time step (s).
    seed : int, default=0
        Seed of the draws.

    Returns
    -------
    np.ndarray[Any, Any]
        Train of 0 and 1, one value for each whole step.

    Raises
    ------
    ValueError
        If ``duration_s`` or ``dt`` is no usable length of time, ``shape`` is not above zero, or a
        number is not finite.
    """
    rng = np.random.default_rng(seed)
    n = steps_within(duration_s, dt)
    train = np.zeros(n)
    if rate_hz <= 0:
        return train
    if not (np.isfinite(rate_hz) and np.isfinite(shape) and shape > 0.0):
        raise ValueError(
            f"rate_hz and shape must be finite and shape above zero, got {rate_hz} and {shape}"
        )
    scale = 1.0 / (rate_hz * shape)
    t = 0.0
    while t < duration_s:
        interval = rng.gamma(shape, scale)
        t += interval
        idx = int(t / dt)
        if idx < n:
            train[idx] = 1.0
    return train


def compound_poisson_process(
    rate_hz: float, burst_mean: float, duration_s: float, dt: float = 0.001, seed: int = 0
) -> np.ndarray[Any, Any]:
    """Generate the bursts of a compound Poisson process as a train of single spikes.

    Events arrive like the spikes of a Poisson process, and each brings a number of spikes drawn
    from a Poisson distribution, so an event can bring none. In the process itself (Snyder &
    Miller 1991) the spikes of an event have the same time. A step of the train holds one spike
    only, so they take one step after the other, starting at the event: a burst of ``k`` spikes
    lasts ``k * dt`` and gets shorter with a smaller ``dt``.

    The train has ``rate_hz * burst_mean`` spikes per second on average, fewer when bursts
    overlap; overlapping spikes become one.

    Parameters
    ----------
    rate_hz : float
        Rate of the events (Hz).
    burst_mean : float
        Mean number of spikes per event.
    duration_s : float
        Length of the train (s); a burst ends with it.
    dt : float, default=0.001
        Time step (s), also the interval between the spikes of a burst.
    seed : int, default=0
        Seed of the draws.

    Returns
    -------
    np.ndarray[Any, Any]
        Train of 0 and 1, one value for each whole step.

    Raises
    ------
    ValueError
        If ``duration_s`` or ``dt`` is no usable length of time, or ``burst_mean`` is negative or
        not finite.
    """
    if not (np.isfinite(burst_mean) and burst_mean >= 0.0):
        raise ValueError(f"burst_mean must be a finite number from zero, got {burst_mean}")
    rng = np.random.default_rng(seed)
    n = steps_within(duration_s, dt)
    train = np.zeros(n)
    events = rng.random(n) < rate_hz * dt
    event_idx = np.where(events)[0]
    for idx in event_idx:
        n_spikes = rng.poisson(burst_mean)
        for s in range(n_spikes):
            offset = idx + s
            if offset < n:
                train[offset] = 1.0
    return train


def surrogate_joint_isi(
    binary_train: np.ndarray[Any, Any], seed: int = 0, dither_ms: float = 10.0, dt: float = 0.001
) -> np.ndarray[Any, Any]:
    """Move every spike within the joint distribution of the intervals before and after it.

    A spike with the intervals ``x`` before and ``y`` after it moves by ``t`` with a probability
    proportional to ``J(x + t, y - t)`` for ``t`` from ``-dither_ms`` to ``dither_ms`` (Louis,
    Gerstein, Grün & Diesmann 2010, Front. Comput. Neurosci. 4:127, doi:10.3389/fncom.2010.00127).
    ``J`` is the square root of the histogram of all pairs of neighbouring intervals up to 100 ms,
    one bin per time step, smoothed with a Gaussian of 3 ms. Short intervals next to long ones, for
    example, stay so. The interval distribution is kept approximately and not exactly.

    Every second spike moves first and the others follow with the new intervals, so that no two
    spikes meet or change places. No interval gets shorter than the shortest one in the train. A
    spike next to an interval above 100 ms has no place in the histogram and moves to every
    allowed time with the same probability.

    Parameters
    ----------
    binary_train : np.ndarray[Any, Any]
        Binary spike train.
    seed : int, default=0
        Seed of the moves.
    dither_ms : float, default=10.0
        Longest move to either side (ms).
    dt : float, default=0.001
        Time step (s).

    Returns
    -------
    np.ndarray[Any, Any]
        Surrogate with the same length and number of spikes. The first and the last spike stay in
        place, so a train with fewer than three spikes comes back as a copy.

    Raises
    ------
    ValueError
        If ``dither_ms`` or ``dt`` is no usable length of time.
    """
    reach = steps_within(dither_ms, dt * 1000)
    moves = np.arange(-reach, reach + 1)
    times = np.flatnonzero(binary_train > 0)
    if times.size < 3:
        return binary_train.copy()
    rng = np.random.default_rng(seed)
    shortest = int(np.diff(times).min())
    joint = _joint_intervals(np.diff(times), shortest, dt)
    longest = joint.shape[0] - 1
    # The spikes with odd numbers have only even ones as neighbours, so each half moves at once.
    for first in (1, 2):
        spikes = np.arange(first, times.size - 1, 2)
        before = (times[spikes] - times[spikes - 1])[:, None] + moves
        after = (times[spikes + 1] - times[spikes])[:, None] - moves
        allowed = (before >= shortest) & (after >= shortest)
        inside = allowed & (before <= longest) & (after <= longest)
        weight = np.zeros(before.shape)
        weight[inside] = joint[before[inside], after[inside]]
        outside = np.maximum(before[:, reach], after[:, reach]) > longest
        uniform = outside | (weight.sum(axis=1) == 0.0)
        weight[uniform] = allowed[uniform]
        cumulative = weight.cumsum(axis=1)
        drawn = rng.random((spikes.size, 1)) * cumulative[:, -1:]
        times[spikes] += moves[(cumulative > drawn).argmax(axis=1)]
    out = np.zeros_like(binary_train)
    out[times] = 1
    return out


def _joint_intervals(
    intervals: np.ndarray[Any, Any], shortest: int, dt: float
) -> np.ndarray[Any, Any]:
    """Return the smoothed root of the histogram of neighbouring intervals, in steps."""
    longest = steps_within(_LONGEST_INTERVAL_MS, dt * 1000)
    joint = np.zeros((longest + 1, longest + 1))
    pairs = np.column_stack([intervals[:-1], intervals[1:]])
    np.add.at(joint, tuple(pairs[(pairs <= longest).all(axis=1)].T), 1.0)
    if shortest <= longest:
        # The smoothing must not lead below the shortest interval, into the refractory time.
        inner = np.sqrt(joint[shortest:, shortest:])
        joint[shortest:, shortest:] = gaussian_filter(inner, _SMOOTHING_MS / (dt * 1000))
    return joint


def surrogate_bin_shuffling(
    binary_train: np.ndarray[Any, Any], bin_size: int = 10, seed: int = 0
) -> np.ndarray[Any, Any]:
    """Put the steps inside every bin into a random order (Hatsopoulos et al. 2003).

    The spike count of each bin stays; the times inside the bins are lost.

    Parameters
    ----------
    binary_train : np.ndarray[Any, Any]
        Binary spike train.
    bin_size : int, default=10
        Steps per bin; the last bin can be shorter.
    seed : int, default=0
        Seed of the random order.

    Returns
    -------
    np.ndarray[Any, Any]
        Surrogate of the same length.

    Raises
    ------
    ValueError
        If a bin has no step.
    """
    if bin_size < 1:
        raise ValueError(f"bin_size must be at least 1, got {bin_size}")
    rng = np.random.default_rng(seed)
    out = binary_train.copy()
    n = out.size
    for start in range(0, n, bin_size):
        end = min(start + bin_size, n)
        chunk = out[start:end].copy()
        rng.shuffle(chunk)
        out[start:end] = chunk
    return out


def surrogate_spike_train_shifting(
    binary_train: np.ndarray[Any, Any], max_shift: int = 50, seed: int = 0
) -> np.ndarray[Any, Any]:
    """Shift the whole train by one random time, round the end (Hatsopoulos et al. 2003).

    All intervals stay except the one across the end; the times relative to other trains are lost.

    Parameters
    ----------
    binary_train : np.ndarray[Any, Any]
        Binary spike train.
    max_shift : int, default=50
        Longest shift to either side in steps.
    seed : int, default=0
        Seed of the shift.

    Returns
    -------
    np.ndarray[Any, Any]
        Surrogate of the same length.

    Raises
    ------
    ValueError
        If ``max_shift`` is negative.
    """
    if max_shift < 0:
        raise ValueError(f"max_shift must be at least 0, got {max_shift}")
    rng = np.random.default_rng(seed)
    shift = rng.integers(-max_shift, max_shift + 1)
    return np.roll(binary_train, shift)
