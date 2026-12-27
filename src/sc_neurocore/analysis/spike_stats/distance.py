# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Spike train distance and similarity metrics

"""Spike train distance and similarity metrics."""

from __future__ import annotations

from collections.abc import Callable
from importlib import import_module
import os as _os
from typing import Any

import numpy as np
from scipy.signal import lfilter

from .rate import instantaneous_rate

# ---------------------------------------------------------------------------
# Rust Acceleration
# ---------------------------------------------------------------------------

_HAS_RUST = False
_ssc: Any = None

if not _os.environ.get("SC_NEUROCORE_NO_RUST"):
    try:
        _ssc = import_module("sc_neurocore.analysis.spike_stats.spike_stats_core")
        _HAS_RUST = True
    except ImportError:
        pass


def van_rossum_distance(
    train_a: np.ndarray[Any, Any],
    train_b: np.ndarray[Any, Any],
    dt: float = 0.001,
    tau_ms: float = 10.0,
) -> float:
    """Compute the distance of two trains filtered with an exponential (van Rossum, 2001).

    Parameters
    ----------
    train_a : np.ndarray[Any, Any]
        First train, one value per step, above 0 for a spike.
    train_b : np.ndarray[Any, Any]
        Second train.
    dt : float, default=0.001
        Length of a step (s).
    tau_ms : float, default=10.0
        Time constant of the exponential (ms).

    Returns
    -------
    float
        Root of the integral of the squared difference divided by the time constant, with the part
        after the last step. One spike more or less gives ``sqrt(1/2)``. NaN without a positive time
        constant.
    """
    tau = tau_ms / 1000.0
    if tau <= 0.0:
        return float("nan")
    n = min(np.size(train_a), np.size(train_b))
    if n == 0:
        return 0.0
    a, b = (np.ascontiguousarray(train[:n], dtype=np.float64) for train in (train_a, train_b))
    if _HAS_RUST and _ssc is not None:
        return float(_ssc.py_van_rossum_distance(a, b, dt, tau_ms))
    decay = np.exp(-dt / tau)
    difference = np.asarray(lfilter([1.0], [1.0, -decay], a - b), dtype=np.float64)
    # Between two steps the difference decays; after the last one it does so for ever.
    integral = (1.0 - decay**2) * np.sum(difference**2) + (decay * difference[-1]) ** 2
    return float(np.sqrt(integral / 2.0))


def victor_purpura_distance(
    times_a: np.ndarray[Any, Any], times_b: np.ndarray[Any, Any], cost_per_s: float = 1000.0
) -> float:
    """Victor-Purpura 1996 -- edit distance between spike time arrays."""
    a = np.ascontiguousarray(times_a, dtype=np.float64)
    b = np.ascontiguousarray(times_b, dtype=np.float64)
    if _HAS_RUST and _ssc is not None:
        return float(_ssc.py_victor_purpura_distance(a, b, cost_per_s))
    na, nb = len(a), len(b)
    if na == 0:
        return float(nb)
    if nb == 0:
        return float(na)
    d = np.zeros((na + 1, nb + 1), dtype=np.float64)
    for i in range(na + 1):
        d[i, 0] = float(i)
    for j in range(nb + 1):
        d[0, j] = float(j)
    for i in range(1, na + 1):
        for j in range(1, nb + 1):
            shift_cost = cost_per_s * abs(a[i - 1] - b[j - 1])
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + shift_cost)
    return float(d[na, nb])


def _finite(times: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """Return the spike times as numbers."""
    times = np.asarray(times, dtype=np.float64)
    if not np.isfinite(times).all():
        raise ValueError("spike times must be finite")
    return times


def _in_window(times: np.ndarray[Any, Any], t_start: float, t_end: float) -> np.ndarray[Any, Any]:
    """Return the sorted spike times inside the recording."""
    if not t_end > t_start:
        raise ValueError("t_end must be later than t_start")
    times = _finite(times)
    kept: np.ndarray[Any, Any] = np.sort(times[(times >= t_start) & (times <= t_end)])
    return kept


def _require_ends(t_start: float, t_end: float) -> None:
    """Refuse a recording without a start or an end; it has no mean over time and no bins."""
    if not (np.isfinite(t_start) and np.isfinite(t_end)):
        raise ValueError("t_start and t_end must be finite")


def _require_bins(n_bins: int, t_start: float, t_end: float) -> None:
    """Refuse a number of bins below one and a recording that cannot be cut into bins."""
    if n_bins < 1:
        raise ValueError("n_bins must be at least 1")
    _require_ends(t_start, t_end)


def _pair(
    times_a: np.ndarray[Any, Any], times_b: np.ndarray[Any, Any], t_start: float, t_end: float
) -> list[np.ndarray[Any, Any]]:
    """Return both trains; one without a spike gets a spike at both ends of the recording."""
    trains = [_in_window(times, t_start, t_end) for times in (times_a, times_b)]
    _require_ends(t_start, t_end)
    return [train if train.size else np.array([t_start, t_end]) for train in trains]


def _train_times(
    train_a: np.ndarray[Any, Any], train_b: np.ndarray[Any, Any], dt: float
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], float, float]:
    """Return the spike times of two binary trains and the times of the first and last step."""
    n = min(np.size(train_a), np.size(train_b))
    a, b = (np.flatnonzero(np.asarray(train[:n]) > 0) * dt for train in (train_a, train_b))
    return a, b, 0.0, (n - 1) * dt


def _intervals(spikes: np.ndarray[Any, Any], t_start: float, t_end: float) -> np.ndarray[Any, Any]:
    """Return the interval before each spike and the one after the last.

    The two intervals that reach over an end of the recording are not known. They count as long as
    the part that was seen, or as the neighbouring interval if that is longer.
    """
    inner = np.diff(spikes)
    ends = [spikes[0] - t_start, *inner[:1]], [t_end - spikes[-1], *inner[-1:]]
    return np.array([max(ends[0]), *inner, max(ends[1])])


def _gaps(spikes: np.ndarray[Any, Any], other: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """Return how far each spike is from the nearest one of the other, sorted train."""
    after = np.minimum(np.searchsorted(other, spikes), other.size - 1)
    before = np.maximum(after - 1, 0)
    gaps: np.ndarray[Any, Any] = np.minimum(
        np.abs(spikes - other[before]), np.abs(other[after] - spikes)
    )
    return gaps


def _pieces(
    trains: list[np.ndarray[Any, Any]], t_start: float, t_end: float
) -> tuple[np.ndarray[Any, Any], list[np.ndarray[Any, Any]]]:
    """Cut the recording at every spike; return the cuts and how many spikes each train has had."""
    cuts = np.unique(np.concatenate([[t_start, t_end], *trains]))
    return cuts, [np.searchsorted(train, cuts[:-1], side="right") for train in trains]


def _isi_curve(
    trains: list[np.ndarray[Any, Any]], t_start: float, t_end: float
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Return the cuts and the ISI-distance at the start and the end of every piece."""
    cuts, seen = _pieces(trains, t_start, t_end)
    x, y = (_intervals(s, t_start, t_end)[k] for s, k in zip(trains, seen, strict=True))
    ratio = np.abs(x - y) / np.maximum(x, y)
    return cuts, ratio, ratio


def _spike_curve(
    trains: list[np.ndarray[Any, Any]], t_start: float, t_end: float, threshold: float = 0.0
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Return the cuts and the SPIKE-distance at the start and the end of every piece."""
    cuts, seen = _pieces(trains, t_start, t_end)
    intervals, starts, ends = [], [], []
    for own, other, k in zip(trains, reversed(trains), seen, strict=True):
        # The other train gets a spike at each end of the recording or one interval further out.
        step = np.diff(other)
        first = min([t_start, *(other[0] - step[:1])])
        last = max([t_end, *(other[-1] + step[-1:])])
        gap = _gaps(own, np.concatenate([[first], other, [last]]))
        # Before the first and after the last spike the gap of that spike holds.
        gap = np.concatenate([gap[:1], gap, gap[-1:]])
        length = _intervals(own, t_start, t_end)
        previous = np.concatenate([own[:1] - length[0], own])[k]
        slope = (gap[k + 1] - gap[k]) / length[k]
        intervals.append(length[k])
        starts.append(gap[k] + slope * (cuts[:-1] - previous))
        ends.append(gap[k] + slope * (cuts[1:] - previous))
    x, y = intervals
    mean = (x + y) / 2.0
    scale = 2.0 * mean * np.maximum(mean, threshold)
    return cuts, (starts[0] * y + starts[1] * x) / scale, (ends[0] * y + ends[1] * x) / scale


def _bin_means(
    curve: tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any]], n_bins: int
) -> np.ndarray[Any, Any]:
    """Average a curve that is linear between its cuts over bins of equal width."""
    cuts, start, end = curve
    _require_bins(n_bins, cuts[0], cuts[-1])
    edges = np.linspace(cuts[0], cuts[-1], n_bins + 1)
    points = np.union1d(cuts, edges)
    piece = np.searchsorted(cuts, points[:-1], side="right") - 1
    along = ((points[:-1] + points[1:]) / 2.0 - cuts[piece]) / np.diff(cuts)[piece]
    area = (start[piece] + (end - start)[piece] * along) * np.diff(points)
    bins = np.searchsorted(edges, points[:-1], side="right") - 1
    means: np.ndarray[Any, Any] = np.bincount(bins, area, minlength=n_bins) / np.diff(edges)
    return means


def isi_distance(
    train_a: np.ndarray[Any, Any], train_b: np.ndarray[Any, Any], dt: float = 0.001
) -> float:
    """Compute the ISI-distance of two trains (Kreuz et al., 2007).

    At every time the interval of the first train around it is compared with that of the second one.
    What counts at the ends of the recording follows the authors' PySpike.

    Parameters
    ----------
    train_a : np.ndarray[Any, Any]
        First train, one value per step, above 0 for a spike.
    train_b : np.ndarray[Any, Any]
        Second train.
    dt : float, default=0.001
        Length of a step (s).

    Returns
    -------
    float
        Mean over time of ``|x - y| / max(x, y)``, between 0 and 1.

    Raises
    ------
    ValueError
        If the recording does not end after its start or a spike time is not finite.
    """
    a, b, t_start, t_end = _train_times(train_a, train_b, dt)
    curve = _isi_curve(_pair(a, b, t_start, t_end), t_start, t_end)
    return float(_bin_means(curve, 1)[0])


def spike_distance(
    times_a: np.ndarray[Any, Any],
    times_b: np.ndarray[Any, Any],
    t_start: float = 0.0,
    t_end: float = 1.0,
) -> float:
    """Compute the SPIKE-distance of two trains (Kreuz et al., 2013).

    At every time it weighs how far the spikes around it are from the nearest spikes of the other
    train, relative to the intervals. What counts at the ends of the recording follows the authors'
    PySpike.

    Parameters
    ----------
    times_a : np.ndarray[Any, Any]
        Spike times of the first train (s).
    times_b : np.ndarray[Any, Any]
        Spike times of the second train (s).
    t_start : float, default=0.0
        Start of the recording (s); earlier spikes are left out.
    t_end : float, default=1.0
        End of the recording (s); later spikes are left out.

    Returns
    -------
    float
        Mean over time, between 0 and 1.

    Raises
    ------
    ValueError
        If the recording does not end after its start or a spike time is not finite.
    """
    trains = _pair(times_a, times_b, t_start, t_end)
    if _HAS_RUST and _ssc is not None:
        return float(_ssc.py_spike_distance(*trains, t_start, t_end))
    return float(_bin_means(_spike_curve(trains, t_start, t_end), 1)[0])


def _coincident(
    spikes: np.ndarray[Any, Any], other: np.ndarray[Any, Any], length: float
) -> np.ndarray[Any, Any]:
    """Tell for each spike whether one of the other train lies within half of all four intervals."""
    if other.size == 0:
        return np.zeros(spikes.size, dtype=bool)

    def shortest(train: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        steps = np.concatenate([[length], np.diff(train), [length]])
        nearest_two: np.ndarray[Any, Any] = np.minimum(steps[:-1], steps[1:])
        return nearest_two

    right = np.clip(np.searchsorted(other, spikes), 1, max(other.size - 1, 1))
    left = right - 1
    right = np.minimum(right, other.size - 1)
    nearest = np.where(spikes - other[left] <= other[right] - spikes, left, right)
    window = np.minimum(shortest(spikes), shortest(other)[nearest]) / 2.0
    hit: np.ndarray[Any, Any] = np.abs(spikes - other[nearest]) < window
    return hit


def _all_coincidences(
    times_a: np.ndarray[Any, Any], times_b: np.ndarray[Any, Any], t_start: float, t_end: float
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Return the times of all spikes and whether each has a partner."""
    a, b = (_in_window(times, t_start, t_end) for times in (times_a, times_b))
    length = t_end - t_start
    hits = np.concatenate([_coincident(a, b, length), _coincident(b, a, length)])
    return np.concatenate([a, b]), hits


def spike_sync(
    times_a: np.ndarray[Any, Any],
    times_b: np.ndarray[Any, Any],
    t_start: float = 0.0,
    t_end: float = 1.0,
) -> float:
    """Compute the SPIKE-synchronisation of two trains (Kreuz et al., 2015).

    Two spikes coincide when they are closer than half of the shortest interval next to them.

    Parameters
    ----------
    times_a : np.ndarray[Any, Any]
        Spike times of the first train (s).
    times_b : np.ndarray[Any, Any]
        Spike times of the second train (s).
    t_start : float, default=0.0
        Start of the recording (s); earlier spikes are left out.
    t_end : float, default=1.0
        End of the recording (s); later spikes are left out.

    Returns
    -------
    float
        Share of the spikes with a partner in the other train; 1 when no train has a spike.

    Raises
    ------
    ValueError
        If the recording does not end after its start or a spike time is not finite.
    """
    if _HAS_RUST and _ssc is not None:
        trains = [_in_window(times, t_start, t_end) for times in (times_a, times_b)]
        return float(_ssc.py_spike_sync(*trains, t_start, t_end))
    _, hits = _all_coincidences(times_a, times_b, t_start, t_end)
    return float(hits.mean()) if hits.size else 1.0


def spike_sync_profile(
    times_a: np.ndarray[Any, Any],
    times_b: np.ndarray[Any, Any],
    n_bins: int = 50,
    t_start: float = 0.0,
    t_end: float = 1.0,
) -> np.ndarray[Any, Any]:
    """Compute the SPIKE-synchronisation over time.

    Parameters
    ----------
    times_a : np.ndarray[Any, Any]
        Spike times of the first train (s).
    times_b : np.ndarray[Any, Any]
        Spike times of the second train (s).
    n_bins : int, default=50
        Number of bins of equal width.
    t_start : float, default=0.0
        Start of the recording (s); earlier spikes are left out.
    t_end : float, default=1.0
        End of the recording (s); later spikes are left out.

    Returns
    -------
    np.ndarray[Any, Any]
        Share of the spikes of each bin that have a partner anywhere in the other train; NaN in a bin
        without a spike.

    Raises
    ------
    ValueError
        If the recording does not end after its start or a spike time is not finite.
    """
    times, hits = _all_coincidences(times_a, times_b, t_start, t_end)
    _require_bins(n_bins, t_start, t_end)
    window = (t_start, t_end)
    count = np.histogram(times, n_bins, window)[0]
    shared = np.histogram(times[hits], n_bins, window)[0]
    share: np.ndarray[Any, Any] = np.divide(
        shared, count, out=np.full(n_bins, np.nan), where=count > 0
    )
    return share


def spike_profile(
    times_a: np.ndarray[Any, Any],
    times_b: np.ndarray[Any, Any],
    n_bins: int = 50,
    t_start: float = 0.0,
    t_end: float = 1.0,
) -> np.ndarray[Any, Any]:
    """Compute the SPIKE-distance over time.

    Parameters
    ----------
    times_a : np.ndarray[Any, Any]
        Spike times of the first train (s).
    times_b : np.ndarray[Any, Any]
        Spike times of the second train (s).
    n_bins : int, default=50
        Number of bins of equal width.
    t_start : float, default=0.0
        Start of the recording (s); earlier spikes are left out.
    t_end : float, default=1.0
        End of the recording (s); later spikes are left out.

    Returns
    -------
    np.ndarray[Any, Any]
        Mean of the distance in each bin; the mean of all bins is `spike_distance`.

    Raises
    ------
    ValueError
        If the recording does not end after its start, a spike time is not finite or there is no bin.
    """
    trains = _pair(times_a, times_b, t_start, t_end)
    return _bin_means(_spike_curve(trains, t_start, t_end), n_bins)


def isi_profile(
    binary_train_a: np.ndarray[Any, Any],
    binary_train_b: np.ndarray[Any, Any],
    dt: float = 0.001,
    n_bins: int = 50,
) -> np.ndarray[Any, Any]:
    """Compute the ISI-distance over time.

    Parameters
    ----------
    binary_train_a : np.ndarray[Any, Any]
        First train, one value per step, above 0 for a spike.
    binary_train_b : np.ndarray[Any, Any]
        Second train.
    dt : float, default=0.001
        Length of a step (s).
    n_bins : int, default=50
        Number of bins of equal width.

    Returns
    -------
    np.ndarray[Any, Any]
        Mean of the distance in each bin; the mean of all bins is `isi_distance`.

    Raises
    ------
    ValueError
        If the recording does not end after its start, a spike time is not finite or there is no bin.
    """
    a, b, t_start, t_end = _train_times(binary_train_a, binary_train_b, dt)
    return _bin_means(_isi_curve(_pair(a, b, t_start, t_end), t_start, t_end), n_bins)


def adaptive_spike_distance(
    times_a: np.ndarray[Any, Any],
    times_b: np.ndarray[Any, Any],
    t_start: float = 0.0,
    t_end: float = 1.0,
    threshold: float | None = None,
) -> float:
    """Compute the adaptive SPIKE-distance (Satuvuori et al., 2017).

    Where both trains fire faster than the threshold, small shifts count less than in
    `spike_distance`, so the differences inside a burst do not hide those between bursts.

    Parameters
    ----------
    times_a : np.ndarray[Any, Any]
        Spike times of the first train (s).
    times_b : np.ndarray[Any, Any]
        Spike times of the second train (s).
    t_start : float, default=0.0
        Start of the recording (s); earlier spikes are left out.
    t_end : float, default=1.0
        End of the recording (s); later spikes are left out.
    threshold : float | None, default=None
        Mean interval (s) below which shifts count less. None takes the root mean square of all
        intervals of both trains.

    Returns
    -------
    float
        Mean over time, never above `spike_distance`.

    Raises
    ------
    ValueError
        If the recording does not end after its start or a spike time is not finite.
    """
    trains = _pair(times_a, times_b, t_start, t_end)
    if threshold is None:
        pool = np.concatenate([_intervals(train, t_start, t_end) for train in trains])
        threshold = float(np.sqrt(np.mean(pool**2)))
    return float(_bin_means(_spike_curve(trains, t_start, t_end, threshold), 1)[0])


def schreiber_similarity(
    train_a: np.ndarray[Any, Any],
    train_b: np.ndarray[Any, Any],
    dt: float = 0.001,
    sigma_ms: float = 5.0,
) -> float:
    """Compute the similarity of two trains filtered with a Gaussian (Schreiber et al., 2003).

    Parameters
    ----------
    train_a : np.ndarray[Any, Any]
        First train, one value per step, above 0 for a spike.
    train_b : np.ndarray[Any, Any]
        Second train.
    dt : float, default=0.001
        Length of a step (s).
    sigma_ms : float, default=5.0
        Standard deviation of the Gaussian (ms).

    Returns
    -------
    float
        Inner product of the filtered trains divided by their norms, between 0 and 1; 0 when a train
        has no spike.
    """
    ra = instantaneous_rate(train_a, dt, "gaussian", sigma_ms)
    rb = instantaneous_rate(train_b, dt, "gaussian", sigma_ms)
    n = min(ra.size, rb.size)
    norms = np.linalg.norm(ra[:n]) * np.linalg.norm(rb[:n])
    return float(ra[:n] @ rb[:n] / norms) if norms > 0.0 else 0.0


def hunter_milton_similarity(
    times_a: np.ndarray[Any, Any], times_b: np.ndarray[Any, Any], tau: float = 0.01
) -> float:
    """Compute the similarity by the nearest spikes (Hunter and Milton, 2003).

    Parameters
    ----------
    times_a : np.ndarray[Any, Any]
        Spike times of the first train (s).
    times_b : np.ndarray[Any, Any]
        Spike times of the second train (s).
    tau : float, default=0.01
        Distance (s) at which a pair of spikes counts ``1 / e``.

    Returns
    -------
    float
        ``exp(-distance / tau)`` to the nearest spike of the other train, averaged over the spikes of
        each train and then over both trains; 0 when a train has no spike.

    Raises
    ------
    ValueError
        If a spike time is not finite.
    """
    a, b = (np.sort(_finite(times)) for times in (times_a, times_b))
    if a.size == 0 or b.size == 0:
        return 0.0
    if _HAS_RUST and _ssc is not None:
        return float(_ssc.py_hunter_milton(a, b, tau))
    means = [np.exp(-_gaps(own, other) / tau).mean() for own, other in ((a, b), (b, a))]
    return float(np.mean(means))


def earth_movers_distance(
    times_a: np.ndarray[Any, Any],
    times_b: np.ndarray[Any, Any],
    t_start: float = 0.0,
    t_end: float = 1.0,
    n_bins: int = 100,
) -> float:
    """Compute the earth mover's distance of the spike times of two trains (Rubner et al., 1998).

    The spikes of each train share a weight of 1. The distance is the least mean time by which this
    weight has to move to turn one distribution into the other, read from histograms.

    Parameters
    ----------
    times_a : np.ndarray[Any, Any]
        Spike times of the first train (s).
    times_b : np.ndarray[Any, Any]
        Spike times of the second train (s).
    t_start : float, default=0.0
        Start of the recording (s); earlier spikes are left out.
    t_end : float, default=1.0
        End of the recording (s); later spikes are left out.
    n_bins : int, default=100
        Number of equal bins of the recording.

    Returns
    -------
    float
        Distance (s), exact to one bin. It is 0 when both trains are silent, and NaN when one is:
        nothing can be moved to where there is no spike.

    Raises
    ------
    ValueError
        If the recording ends before its start or never, or there is no bin.
    """
    _require_bins(n_bins, t_start, t_end)
    if t_end < t_start:
        raise ValueError("t_end must not be earlier than t_start")
    edges = np.linspace(t_start, t_end, n_bins + 1)
    counts = np.array([np.histogram(times, bins=edges)[0] for times in (times_a, times_b)])
    spikes = counts.sum(axis=1, keepdims=True)
    if not spikes.all():
        return float("nan") if spikes.any() else 0.0
    ahead = np.cumsum(counts / spikes, axis=1)
    return float(np.sum(np.abs(ahead[0] - ahead[1])) * (t_end - t_start) / n_bins)


def multi_neuron_victor_purpura(
    spike_times_list: list[np.ndarray[Any, Any]], cost_per_s: float = 1000.0
) -> np.ndarray[Any, Any]:
    """All-pairs Victor-Purpura distance matrix."""
    if _HAS_RUST and _ssc is not None:
        arrs = [np.ascontiguousarray(s, dtype=np.float64) for s in spike_times_list]
        flat = _ssc.py_multi_neuron_vp(arrs, cost_per_s)
        n = len(spike_times_list)
        return np.asarray(flat).reshape(n, n)
    n = len(spike_times_list)
    mat = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            d = victor_purpura_distance(spike_times_list[i], spike_times_list[j], cost_per_s)
            mat[i, j] = mat[j, i] = d
    return mat


def generalized_victor_purpura(
    times_a: np.ndarray[Any, Any],
    times_b: np.ndarray[Any, Any],
    cost_func: Callable[[float], float] | None = None,
) -> float:
    """Generalised Victor-Purpura with arbitrary cost function. Victor & Purpura 1997.

    cost_func(dt) returns the cost of shifting a spike by dt seconds.
    Default: linear cost q*|dt| with q=1000.
    """

    def linear_cost(delta_t: float) -> float:
        return 1000.0 * abs(delta_t)

    cost = linear_cost if cost_func is None else cost_func
    na, nb = len(times_a), len(times_b)
    if na == 0:
        return float(nb)
    if nb == 0:
        return float(na)
    d = np.zeros((na + 1, nb + 1))
    for i in range(na + 1):
        d[i, 0] = float(i)
    for j in range(nb + 1):
        d[0, j] = float(j)
    for i in range(1, na + 1):
        for j in range(1, nb + 1):
            shift = cost(times_a[i - 1] - times_b[j - 1])
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + shift)
    return float(d[na, nb])


def spike_distance_matrix(
    spike_times_list: list[np.ndarray[Any, Any]],
    metric: str = "spike_distance",
    t_start: float = 0.0,
    t_end: float = 1.0,
) -> np.ndarray[Any, Any]:
    """Compute the distances between all pairs of trains.

    Parameters
    ----------
    spike_times_list : list[np.ndarray[Any, Any]]
        Spike times of each train (s).
    metric : str, default='spike_distance'
        ``spike_distance``, ``spike_sync`` (1 minus the synchronisation) or ``victor_purpura``.
    t_start : float, default=0.0
        Start of the recording (s); earlier spikes are left out.
    t_end : float, default=1.0
        End of the recording (s); later spikes are left out.

    Returns
    -------
    np.ndarray[Any, Any]
        Symmetric matrix with zeros on the diagonal.

    Raises
    ------
    ValueError
        If the metric is not known, or the recording does not end after its start.
    """
    funcs: dict[str, Callable[[np.ndarray[Any, Any], np.ndarray[Any, Any]], float]] = {
        "spike_distance": lambda a, b: spike_distance(a, b, t_start, t_end),
        "spike_sync": lambda a, b: 1.0 - spike_sync(a, b, t_start, t_end),
        "victor_purpura": lambda a, b: victor_purpura_distance(a, b),
    }
    if metric not in funcs:
        raise ValueError(f"metric must be one of {sorted(funcs)}, not {metric!r}")
    n = len(spike_times_list)
    mat = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            mat[i, j] = mat[j, i] = funcs[metric](spike_times_list[i], spike_times_list[j])
    return mat
