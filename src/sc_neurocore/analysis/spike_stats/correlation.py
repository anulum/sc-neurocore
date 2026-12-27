# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Cross-correlation, synchrony, and covariance measures

"""Cross-correlation, synchrony, and covariance measures for spike trains."""

from __future__ import annotations

import math
import os as _os
from importlib import import_module
from typing import Any

import numpy as np

from sc_neurocore.utils.steps import steps_within

from .basic import bin_spike_train, spike_times
from .lfp import _averaged_coherence

_HAS_RUST = False
_ssc: Any = None  # the optional native extension

if not _os.environ.get("SC_NEUROCORE_NO_RUST"):
    try:
        _ssc = import_module("sc_neurocore.analysis.spike_stats.spike_stats_core")

        _HAS_RUST = True
    except ImportError:
        pass


def cross_correlation(
    train_a: np.ndarray[Any, Any],
    train_b: np.ndarray[Any, Any],
    max_lag_ms: float = 50.0,
    dt: float = 0.001,
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Compute the normalised cross-correlogram between two spike trains.

    Parameters
    ----------
    train_a : np.ndarray[Any, Any]
        First one-dimensional spike train.
    train_b : np.ndarray[Any, Any]
        Second one-dimensional spike train.
    max_lag_ms : float, default=50.0
        Maximum lag magnitude in milliseconds; must be finite and non-negative.
    dt : float, default=0.001
        Sampling timestep in seconds; must be finite and positive.

    Returns
    -------
    tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]
        ``(correlation, lags_ms)`` spanning ``[-max_lag, +max_lag]`` timesteps;
        lags whose magnitude reaches or exceeds the shared train length carry
        zero overlap and evaluate to ``0.0``.

    Raises
    ------
    ValueError
        If ``dt`` is not positive and finite, ``max_lag_ms`` is negative or
        non-finite, or either spike train is not one-dimensional or contains
        non-finite or non-real values.
    """
    if (
        isinstance(dt, bool)
        or not isinstance(dt, (int, float, np.integer, np.floating))
        or not math.isfinite(float(dt))
        or float(dt) <= 0.0
    ):
        raise ValueError(f"dt must be finite and positive, got {dt!r}")
    if (
        isinstance(max_lag_ms, bool)
        or not isinstance(max_lag_ms, (int, float, np.integer, np.floating))
        or not math.isfinite(float(max_lag_ms))
        or float(max_lag_ms) < 0.0
    ):
        raise ValueError(f"max_lag_ms must be finite and non-negative, got {max_lag_ms!r}")
    dt_f = float(dt)
    max_lag_ms_f = float(max_lag_ms)
    raw_a = np.asarray(train_a)
    raw_b = np.asarray(train_b)
    if raw_a.ndim != 1 or raw_b.ndim != 1:
        raise ValueError("spike trains must be one-dimensional arrays")
    if (
        raw_a.dtype == np.object_
        or raw_b.dtype == np.object_
        or np.iscomplexobj(raw_a)
        or np.iscomplexobj(raw_b)
    ):
        raise ValueError("spike trains must contain only finite real values")
    arr_a = raw_a.astype(np.float64)
    arr_b = raw_b.astype(np.float64)
    if not (np.all(np.isfinite(arr_a)) and np.all(np.isfinite(arr_b))):
        raise ValueError("spike trains must contain only finite values")

    max_lag = steps_within(max_lag_ms_f, dt_f * 1000.0)
    lags = np.arange(-max_lag, max_lag + 1)
    cc = np.zeros(len(lags), dtype=np.float64)
    lags_ms = lags * dt_f * 1000.0
    n = min(arr_a.size, arr_b.size)
    if n == 0:
        return cc, lags_ms

    a = arr_a[:n] - raw_a[:n].mean()
    b = arr_b[:n] - raw_b[:n].mean()
    norm = float(np.sqrt(np.sum(a**2) * np.sum(b**2)))
    if norm == 0.0:
        return cc, lags_ms

    for idx, lag in enumerate(lags):
        lag_steps = int(lag)
        overlap = n - abs(lag_steps)
        if overlap <= 0:
            continue
        if lag_steps >= 0:
            cc[idx] = float(np.sum(a[:overlap] * b[lag_steps : lag_steps + overlap]))
        else:
            offset = -lag_steps
            cc[idx] = float(np.sum(a[offset : offset + overlap] * b[:overlap]))
    cc /= norm
    return cc, lags_ms


def pairwise_correlation(
    trains: list[np.ndarray[Any, Any]], dt: float = 0.001
) -> np.ndarray[Any, Any]:
    """Compute the pairwise Pearson correlation matrix across spike trains.

    Parameters
    ----------
    trains : list[np.ndarray[Any, Any]]
        Binary spike trains aligned to a shared sampling clock.
    dt : float, default=0.001
        Sampling timestep in seconds (retained for API symmetry).

    Returns
    -------
    np.ndarray[Any, Any]
        Symmetric ``(n_neurons, n_neurons)`` correlation matrix, or ``(1, 0)``
        when ``trains`` is empty.
    """
    _ = dt
    n = len(trains)
    if n == 0:
        return np.array([[]])
    min_len = min(t.size for t in trains)
    mat = np.array([t[:min_len].astype(np.float64) for t in trains])
    matrix: np.ndarray[Any, Any] = np.atleast_2d(np.corrcoef(mat))
    return matrix


def _partners(
    spikes: np.ndarray[Any, Any], other: np.ndarray[Any, Any], within: int
) -> np.ndarray[Any, Any]:
    """Count for each spike the spikes of the other train at most ``within`` steps away.

    Both trains are step numbers: a difference of two times in seconds can fall on either side of
    the limit, that of two whole numbers cannot.
    """
    after = np.searchsorted(other, spikes + within, side="right")
    count: np.ndarray[Any, Any] = after - np.searchsorted(other, spikes - within, side="left")
    return count


def event_synchronization(
    train_a: np.ndarray[Any, Any],
    train_b: np.ndarray[Any, Any],
    dt: float = 0.001,
    tau_ms: float = 5.0,
) -> float:
    """Compute the event synchronisation of two trains (Quian Quiroga et al., 2002).

    It is ``Q = c / sqrt(m_a * m_b)`` with ``c`` the number of pairs of spikes that are at most
    ``tau`` apart and ``m_a``, ``m_b`` the spikes of the trains: equations 1 to 3 of
    doi:10.1103/PhysRevE.66.041904 with one ``tau`` for the whole recording.

    Parameters
    ----------
    train_a : np.ndarray[Any, Any]
        First train, one value per step, above 0 for a spike.
    train_b : np.ndarray[Any, Any]
        Second train.
    dt : float, default=0.001
        Length of a step (s).
    tau_ms : float, default=5.0
        Largest distance of a pair (ms), counted in whole steps.

    Returns
    -------
    float
        Between 0 and 1 while ``tau_ms`` is below half of the shortest interval of a train. Above
        that a spike can belong to several pairs and the value can exceed 1. 0 when a train has no
        spike.

    Raises
    ------
    ValueError
        If ``dt`` is not above 0 or ``tau_ms`` is negative, or a train is not finite.
    """
    within = steps_within(tau_ms, dt * 1000.0)
    a, b = (spike_times(train, 1.0) for train in (train_a, train_b))
    if a.size == 0 or b.size == 0:
        return 0.0
    if _HAS_RUST and _ssc is not None:
        # The native count takes pairs closer than its limit; half a step more lets the last one in.
        return float(_ssc.py_event_synchronization(a, b, within + 0.5))
    return float(_partners(a, b, within).sum() / math.sqrt(a.size * b.size))


def spike_train_coherence(
    train_a: np.ndarray[Any, Any],
    train_b: np.ndarray[Any, Any],
    dt: float = 0.001,
    segment: int | None = None,
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Compute the magnitude-squared coherence between two spike trains.

    The spectra are averaged over half-overlapping segments with a Hann window (Welch 1967); of a
    single segment the coherence is 1 at every frequency. Independent trains give about 1 divided
    by the number of segments and not 0.

    Parameters
    ----------
    train_a : np.ndarray[Any, Any]
        First binary spike train.
    train_b : np.ndarray[Any, Any]
        Second binary spike train.
    dt : float, default=0.001
        Time step (s).
    segment : int | None, default=None
        Samples per segment; ``None`` cuts the recording into eight segments.

    Returns
    -------
    tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]
        Coherence in [0, 1] and the frequencies (Hz); 0 where one of the trains has no power, and
        two empty arrays for fewer than nine shared samples.

    Raises
    ------
    ValueError
        If the segment does not fit twice into the recording, or ``dt`` is not above zero.
    """
    return _averaged_coherence(train_a, train_b, dt, segment)


def _tiling_term(
    spikes: np.ndarray[Any, Any], other: np.ndarray[Any, Any], within: int, steps: int
) -> float:
    """Return ``(P - T) / (1 - P * T)`` for the spikes of one train and the tiles of the other."""
    share = float(np.mean(_partners(spikes, other, within) > 0))
    first = np.maximum(other - within, 0.0)
    last = np.minimum(other + within, steps)
    uncovered = np.maximum(first[1:] - last[:-1], 0.0).sum()
    tiled = float(last[-1] - first[0] - uncovered) / steps
    # Tiles over the whole recording hold every spike; the limit of the term for P = 1 is 1.
    return 1.0 if share * tiled == 1.0 else (share - tiled) / (1.0 - share * tiled)


def spike_time_tiling_coefficient(
    train_a: np.ndarray[Any, Any],
    train_b: np.ndarray[Any, Any],
    dt_param: float = 0.001,
    delta_ms: float = 5.0,
) -> float:
    """Compute the spike time tiling coefficient of two trains (Cutts and Eglen, 2014).

    It is ``((P_A - T_B) / (1 - P_A * T_B) + (P_B - T_A) / (1 - P_B * T_A)) / 2``. ``P_A`` is the
    share of the spikes of A at most ``delta`` away from one of B, ``T_A`` the share of the
    recording at most ``delta`` away from a spike of A (doi:10.1523/JNEUROSCI.2767-14.2014). A term
    is 1 where the windows cover the whole recording.

    Parameters
    ----------
    train_a : np.ndarray[Any, Any]
        First train, one value per step, above 0 for a spike.
    train_b : np.ndarray[Any, Any]
        Second train.
    dt_param : float, default=0.001
        Length of a step (s).
    delta_ms : float, default=5.0
        Reach of the window to each side of a spike (ms), counted in whole steps.

    Returns
    -------
    float
        Between -1 and 1. 0 when a train has no spike, where the coefficient is not defined.

    Raises
    ------
    ValueError
        If ``dt_param`` is not above 0 or ``delta_ms`` is negative, or a train is not finite.
    """
    within = steps_within(delta_ms, dt_param * 1000.0)
    steps = max(np.size(train_a), np.size(train_b))
    a, b = (spike_times(train, 1.0) for train in (train_a, train_b))
    if a.size == 0 or b.size == 0:
        return 0.0
    return (_tiling_term(a, b, within, steps) + _tiling_term(b, a, within, steps)) / 2.0


def covariance_matrix(
    trains: list[np.ndarray[Any, Any]], bin_size: int = 10
) -> np.ndarray[Any, Any]:
    """Compute the covariance of the spike counts of all pairs of trains.

    It is the sample covariance, the sum over the bins divided by their number minus 1; the
    correlation of the counts in de la Rocha et al. (2007) is made of it.

    Parameters
    ----------
    trains : list[np.ndarray[Any, Any]]
        One binary spike train per neuron.
    bin_size : int, default=10
        Number of time steps per count bin.

    Returns
    -------
    np.ndarray[Any, Any]
        Symmetric matrix with one row per neuron and the variances on the diagonal.

    Raises
    ------
    ValueError
        If there is no train, or one is shorter than two bins.
    """
    counts = [bin_spike_train(train, bin_size) for train in trains]
    shortest = min((row.size for row in counts), default=0)
    if shortest < 2:
        raise ValueError("a covariance needs trains with at least two bins")
    return np.atleast_2d(np.cov([row[:shortest] for row in counts]))


def autocorrelation_time(
    binary_train: np.ndarray[Any, Any], dt: float = 0.001, max_lag_ms: float = 100.0
) -> float:
    """Sum the normalised autocorrelation of a train over the lags after 0.

    The sum is ``dt * (r(1) + ... + r(K))``, where ``r(k)`` is the sum of the products of the train
    without its mean and itself ``k`` steps later, divided by the sum of the squares. It ends before
    the first negative value, at the latest with the lag ``max_lag_ms``.

    Parameters
    ----------
    binary_train : np.ndarray[Any, Any]
        Binary spike train.
    dt : float, default=0.001
        Time step (s).
    max_lag_ms : float, default=100.0
        Longest lag that is counted (ms).

    Returns
    -------
    float
        Time (s); 0 for a train that does not vary.

    Raises
    ------
    ValueError
        If ``dt`` is not above 0 or ``max_lag_ms`` is negative.
    """
    max_lag = steps_within(max_lag_ms, dt * 1000)
    x = binary_train.astype(np.float64) - binary_train.mean()
    var = np.sum(x**2)
    if var == 0:
        return 0.0
    tau = 0.0
    for lag in range(1, min(max_lag, x.size - 1) + 1):
        ac = np.sum(x[: x.size - lag] * x[lag:]) / var
        if ac < 0:
            break
        tau += ac * dt
    return float(tau)


def _counts_by_trial(trains: list[np.ndarray[Any, Any]], bin_size: int) -> np.ndarray[Any, Any]:
    """Return the spike counts by neuron, trial and bin; a one-dimensional train is one trial."""
    trials = [np.atleast_2d(np.asarray(train)) for train in trains]
    if any(train.ndim != 2 for train in trials) or len({train.shape[0] for train in trials}) != 1:
        raise ValueError("every neuron needs an array of trials by steps with the same trials")
    counts = [[bin_spike_train(row, bin_size) for row in train] for train in trials]
    shortest = min(row.size for train in counts for row in train)
    return np.array([[row[:shortest] for row in train] for train in counts], dtype=np.float64)


def _correlation_of_rows(rows: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """Return the Pearson correlation of centred rows; 0 where a row does not vary."""
    size = np.sqrt((rows**2).sum(axis=1))
    scale = np.outer(size, size)
    result: np.ndarray[Any, Any] = np.divide(
        rows @ rows.T, scale, out=np.zeros_like(scale), where=scale > 0.0
    )
    np.fill_diagonal(result, 1.0)
    return result


def noise_correlation(
    trains: list[np.ndarray[Any, Any]], bin_size: int = 50
) -> np.ndarray[Any, Any]:
    """Compute the noise correlation of neurons over repeated trials (Averbeck and Lee, 2006).

    It is the correlation of what remains of the spike counts after the mean over the trials of
    the same stimulus is taken from every neuron and bin: the variability that two neurons share.

    Parameters
    ----------
    trains : list[np.ndarray[Any, Any]]
        One array per neuron with one binary spike train per row; row ``k`` is the same trial for
        all neurons.
    bin_size : int, default=50
        Number of time steps per count bin.

    Returns
    -------
    np.ndarray[Any, Any]
        Symmetric matrix with one row per neuron; 0 for a neuron whose counts do not vary from
        trial to trial.

    Raises
    ------
    ValueError
        If there are fewer than two trials, or the neurons have different numbers of trials.
    """
    counts = _counts_by_trial(trains, bin_size)
    if counts.shape[1] < 2:
        raise ValueError("noise_correlation needs at least two trials per neuron")
    residuals = counts - counts.mean(axis=1, keepdims=True)
    return _correlation_of_rows(residuals.reshape(len(trains), -1))


def signal_correlation(
    trains: list[np.ndarray[Any, Any]], bin_size: int = 50
) -> np.ndarray[Any, Any]:
    """Compute the correlation of the neurons' mean responses over time.

    Parameters
    ----------
    trains : list[np.ndarray[Any, Any]]
        One array per neuron with one binary spike train per row, or a single train. The counts are
        averaged over the trials first.
    bin_size : int, default=50
        Number of time steps per count bin.

    Returns
    -------
    np.ndarray[Any, Any]
        Symmetric matrix with one row per neuron; 0 for a neuron whose mean response is constant.

    Raises
    ------
    ValueError
        If the neurons have different numbers of trials.
    """
    responses = _counts_by_trial(trains, bin_size).mean(axis=1)
    return _correlation_of_rows(responses - responses.mean(axis=1, keepdims=True))


def spike_count_covariance(
    trains: list[np.ndarray[Any, Any]], window: int = 50
) -> np.ndarray[Any, Any]:
    """Compute windowed spike-count covariance (Kohn & Smith, 2005).

    Parameters
    ----------
    trains : list[np.ndarray[Any, Any]]
        Binary spike trains across neurons.
    window : int, default=50
        Number of timesteps per count window.

    Returns
    -------
    np.ndarray[Any, Any]
        ``(n_neurons, n_neurons)`` windowed spike-count covariance matrix.
    """
    return covariance_matrix(trains, bin_size=window)


def joint_psth(
    train_a: np.ndarray[Any, Any], train_b: np.ndarray[Any, Any], bin_size: int = 10
) -> np.ndarray[Any, Any]:
    """Compute the joint PSTH of two neurons without the part of their rates (Aertsen et al., 1989).

    For the bins ``u`` and ``v`` it is the mean over the trials of ``n_a(u) * n_b(v)`` minus the
    product of the two means, the PSTHs: the covariance of the counts from trial to trial
    (doi:10.1152/jn.1989.61.5.900).

    Parameters
    ----------
    train_a : np.ndarray[Any, Any]
        Trains of the first neuron, one trial per row.
    train_b : np.ndarray[Any, Any]
        Trains of the second neuron; row ``k`` is the same trial.
    bin_size : int, default=10
        Number of time steps per count bin.

    Returns
    -------
    np.ndarray[Any, Any]
        One row per bin of the first neuron and one column per bin of the second; about 0 for
        neurons that share the stimulus only.

    Raises
    ------
    ValueError
        If there are fewer than two trials, or the neurons have different numbers of trials.
    """
    counts = _counts_by_trial([train_a, train_b], bin_size)
    trials = counts.shape[1]
    if trials < 2:
        raise ValueError("joint_psth needs at least two trials per neuron")
    a, b = counts - counts.mean(axis=1, keepdims=True)
    result: np.ndarray[Any, Any] = a.T @ b / trials
    return result


def coincidence_index(
    train_a: np.ndarray[Any, Any],
    train_b: np.ndarray[Any, Any],
    dt: float = 0.001,
    delta_ms: float = 2.0,
) -> float:
    """Compute the correlation index of two trains (Joris et al., 2006).

    It is the number of pairs of spikes at most ``delta`` apart, divided by the number that two
    independent trains of the same rates have on average, ``r_a * r_b * w * D`` with the duration
    ``D`` and the width ``w`` of the window (doi:10.1016/j.heares.2006.03.010). A window that
    reaches ``k`` steps to each side is ``2 * k + 1`` steps wide.

    Parameters
    ----------
    train_a : np.ndarray[Any, Any]
        First train, one value per step, above 0 for a spike.
    train_b : np.ndarray[Any, Any]
        Second train.
    dt : float, default=0.001
        Length of a step (s).
    delta_ms : float, default=2.0
        Largest distance of a pair (ms), counted in whole steps.

    Returns
    -------
    float
        1 for as many coincidences as by chance, more for synchronous trains and 0 without any
        coincidence; there is no upper limit. NaN when a train has no spike.

    Raises
    ------
    ValueError
        If ``dt`` is not above 0 or ``delta_ms`` is negative, or a train is not finite.
    """
    within = steps_within(delta_ms, dt * 1000.0)
    steps = max(np.size(train_a), np.size(train_b))
    a, b = (spike_times(train, 1.0) for train in (train_a, train_b))
    if a.size == 0 or b.size == 0:
        return float("nan")
    by_chance = a.size * b.size * (2 * within + 1) / steps
    return float(_partners(a, b, within).sum() / by_chance)
