# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Spike train variability and regularity measures

"""Spike train variability and regularity measures."""

from __future__ import annotations

import math
import os as _os
from typing import Any

import numpy as np

# cv_isi and fano_factor are defined by the shipped core and re-exported here.
from sc_neurocore.spike_train_statistics.variability import cv_isi as cv_isi
from sc_neurocore.spike_train_statistics.variability import fano_factor as fano_factor
from sc_neurocore.spike_train_statistics.variability import (
    permutation_entropy as _core_permutation_entropy,
)

from .basic import isi, spike_times

# ---------------------------------------------------------------------------
# Rust Acceleration
# ---------------------------------------------------------------------------

_HAS_RUST = False
_ssc = None

if not _os.environ.get("SC_NEUROCORE_NO_RUST"):
    try:
        from sc_neurocore.analysis.spike_stats import spike_stats_core as _ssc  # type: ignore[attr-defined,no-redef]

        _HAS_RUST = True
    except ImportError:
        pass


def cv2(binary_train: np.ndarray[Any, Any], dt: float = 0.001) -> float:
    """Local coefficient of variation CV2. Holt et al. 1996.

    CV2 = mean(2|ISI_{i+1} - ISI_i| / (ISI_{i+1} + ISI_i)).
    Less sensitive to firing rate changes than global CV.
    """
    intervals = isi(binary_train, dt)
    if intervals.size < 2:
        return float("nan")
    diffs = np.abs(np.diff(intervals))
    sums = intervals[:-1] + intervals[1:]
    valid = sums > 0
    if not valid.any():
        return float("nan")
    return float(np.mean(2.0 * diffs[valid] / sums[valid]))


def local_variation(binary_train: np.ndarray[Any, Any], dt: float = 0.001) -> float:
    """Local variation LV. Shinomoto et al. 2003.

    LV = (3/(N-1)) * sum((ISI_i - ISI_{i+1})^2 / (ISI_i + ISI_{i+1})^2).
    LV=1 for Poisson, <1 for regular, >1 for bursty.
    """
    intervals = isi(binary_train, dt)
    n = intervals.size
    if n < 2:
        return float("nan")
    diffs = np.diff(intervals)
    sums = intervals[:-1] + intervals[1:]
    valid = sums > 0
    if not valid.any():
        return float("nan")
    return float(3.0 / (n - 1) * np.sum((diffs[valid] / sums[valid]) ** 2))


def lvr(
    binary_train: np.ndarray[Any, Any], dt: float = 0.001, refractoriness_ms: float = 5.0
) -> float:
    """Return the revised local variation LvR of the inter-spike intervals.

    The local variation of neighbouring intervals ``I_i`` and ``I_(i+1)`` with a term that makes up
    for the refractory period ``R``::

        LvR = 3 < (1 - 4 I_i I_(i+1) / (I_i + I_(i+1))^2) (1 + 4 R / (I_i + I_(i+1))) >

    (Shinomoto et al. 2009, doi:10.1371/journal.pcbi.1000433, equation 3).

    Parameters
    ----------
    binary_train : np.ndarray[Any, Any]
        Binary spike train.
    dt : float, default=0.001
        Length of one step in seconds.
    refractoriness_ms : float, default=5.0
        The constant ``R`` in milliseconds. At 5 ms the measure told the 1,307 neurons of the paper
        apart best; 0 gives the plain local variation.

    Returns
    -------
    float
        LvR, 0 for equal intervals. NaN with fewer than two intervals.
    """
    intervals = isi(binary_train, dt)
    sums = intervals[:-1] + intervals[1:]
    valid = sums > 0
    if not valid.any():
        return float("nan")
    sums, products = sums[valid], (intervals[:-1] * intervals[1:])[valid]
    refractoriness = 1.0 + 4.0 * (refractoriness_ms / 1000.0) / sums
    return float(3.0 * np.mean((1.0 - 4.0 * products / sums**2) * refractoriness))


def isi_entropy(binary_train: np.ndarray[Any, Any], dt: float = 0.001, bins: int = 20) -> float:
    """Return the Shannon entropy of a histogram of the inter-spike intervals.

    The bins divide the range from the shortest to the longest interval of the train, so the
    entropy says how evenly the intervals fill this range and not how wide it is. The largest
    value, ``log2(bins)``, belongs to intervals spread evenly over the range. A Poisson train stays
    below it, because its short intervals are more frequent.

    Parameters
    ----------
    binary_train : np.ndarray[Any, Any]
        Binary spike train.
    dt : float, default=0.001
        Length of one step in seconds. It does not change the result.
    bins : int, default=20
        Number of bins of the histogram, at least 1.

    Returns
    -------
    float
        Entropy in bits, 0 for a regular train. NaN with fewer than two intervals.
    """
    # In seconds, rounding would divide equal intervals at the edge of a bin between two bins.
    intervals = isi(binary_train, 1.0)
    if intervals.size < 2:
        return float("nan")
    counts = np.histogram(intervals, bins=bins)[0]
    p = counts[counts > 0] / intervals.size
    return float(np.sum(p * np.log2(1.0 / p)))


def lempel_ziv_complexity(binary_train: np.ndarray[Any, Any]) -> float:
    """Return the Lempel-Ziv complexity of a train, relative to its length.

    The train is cut from the start into words. Each word is the shortest one that does not occur
    before, where an earlier occurrence may begin at any step before the word and reach into it.
    The train ``0 001 10 100 1000 101`` has six words. The number of words ``c`` is divided by its
    limit for a random train of ``N`` steps, half of them with a spike::

        C = c / (N / log2(N))

    (Lempel & Ziv 1976, doi:10.1109/TIT.1976.1055501).

    Parameters
    ----------
    binary_train : np.ndarray[Any, Any]
        Binary spike train.

    Returns
    -------
    float
        Near 1 for a long random train with a spike in half of the steps, near 0 for a long
        regular one, and 0 for a train without steps.
    """
    n = binary_train.size
    if n == 0:
        return 0.0
    spikes = np.ascontiguousarray(binary_train > 0)
    if _HAS_RUST and _ssc is not None:
        return float(_ssc.py_lempel_ziv_complexity(spikes.astype(np.uint8)))
    s = spikes.tobytes()
    words = start = 0
    while start < n:
        length, origin = 1, 0
        # A longer word cannot begin earlier than the first place of the shorter one.
        while start + length <= n:
            origin = s.find(s[start : start + length], origin, start + length - 1)
            if origin < 0:
                break
            length += 1
        words += 1
        start += length
    return float(words * np.log2(max(n, 2)) / n)


def approximate_entropy(
    binary_train: np.ndarray[Any, Any], m: int = 2, r_factor: float = 0.2
) -> float:
    """Approximate entropy (ApEn). Pincus 1991."""
    x = binary_train.astype(np.float64)
    n = x.size
    if n < m + 2:
        return float("nan")
    r = float(r_factor * x.std())
    if r <= 0:
        r = 0.01
    if _HAS_RUST and _ssc is not None:
        return float(_ssc.py_approximate_entropy(np.ascontiguousarray(x), m, r))

    def _phi(dim: int) -> float:
        # _phi is only called with dim in {m, m+1}; the n < m + 2 guard above
        # ensures n >= m + 2 > dim, so n - dim + 1 >= 2 and the template list is
        # never empty.
        templates = np.array([x[i : i + dim] for i in range(n - dim + 1)])
        count = np.zeros(len(templates))
        for i in range(len(templates)):
            dists = np.max(np.abs(templates - templates[i]), axis=1)
            count[i] = np.sum(dists <= r)
        count /= len(templates)
        return float(np.mean(np.log(count + 1e-30)))

    return float(_phi(m) - _phi(m + 1))


def sample_entropy(binary_train: np.ndarray[Any, Any], m: int = 2, r_factor: float = 0.2) -> float:
    """Return the sample entropy SampEn of a train.

    Two stretches of ``m`` steps match when no step differs by more than ``r``. Of the pairs that
    match, ``B`` in number, ``A`` match in the step after them too::

        SampEn = -ln(A / B)

    Both numbers count the same ``N - m`` stretches, those that have a step after them, and no
    stretch is compared with itself (Richman & Moorman 2000,
    doi:10.1152/ajpheart.2000.278.6.H2039).

    Parameters
    ----------
    binary_train : np.ndarray[Any, Any]
        Spike train or any other series, one value per step.
    m : int, default=2
        Length of the stretches.
    r_factor : float, default=0.2
        The tolerance ``r`` as a share of the standard deviation of the series.

    Returns
    -------
    float
        Sample entropy in nats, 0 for a series that repeats itself. Infinite when no match lasts a
        step longer; NaN when nothing matches or there are fewer than ``m + 2`` steps.

    Raises
    ------
    ValueError
        If ``m`` or ``r_factor`` is negative.
    """
    if m < 0 or r_factor < 0:
        raise ValueError(f"m and r_factor must not be negative, got {m}, {r_factor}")
    x = np.ascontiguousarray(binary_train, dtype=np.float64)
    if x.size < m + 2:
        return float("nan")
    r = float(r_factor * x.std())
    if _HAS_RUST and _ssc is not None:
        return float(_ssc.py_sample_entropy(x, m, r))
    stretches = np.lib.stride_tricks.sliding_window_view(x, m + 1)
    matches = longer = 0
    for i, stretch in enumerate(stretches[:-1]):
        close = np.abs(stretches[i + 1 :] - stretch) <= r
        match = close[:, :m].all(axis=1)
        matches += int(np.count_nonzero(match))
        longer += int(np.count_nonzero(match & close[:, m]))
    if matches == 0:
        return float("nan")
    return math.log(matches / longer) if longer else math.inf


def permutation_entropy(
    binary_train: np.ndarray[Any, Any], order: int = 3, delay: int = 1
) -> float:
    """Bandt-Pompe permutation entropy. Bandt & Pompe 2002.

    Uses the Rust helper when it is built, otherwise
    :func:`sc_neurocore.spike_train_statistics.permutation_entropy`, which
    defines the result and refuses ``order`` or ``delay`` below 1.
    """
    if _HAS_RUST and _ssc is not None and order >= 1 and delay >= 1:
        x = binary_train.astype(np.float64)
        if x.size >= order * delay:
            return float(_ssc.py_permutation_entropy(np.ascontiguousarray(x), order, delay))
    return _core_permutation_entropy(binary_train, order, delay)


def hurst_exponent(binary_train: np.ndarray[Any, Any], min_window: int = 10) -> float:
    """Return the scaling exponent of a detrended fluctuation analysis.

    The train without its mean is summed up, cut into windows and freed from a straight line in
    each. The exponent is the slope of the logarithm of what remains, as a root mean square,
    against that of the window (Peng et al. 1994, doi:10.1103/PhysRevE.49.1685). The windows grow
    from ``min_window`` steps by half to a quarter of the train.

    Parameters
    ----------
    binary_train : np.ndarray[Any, Any]
        Spike train, one entry per time step.
    min_window : int, default=10
        Steps of the smallest window, 3 or more, because a line fits two steps without a remainder.

    Returns
    -------
    float
        0.5 without correlation, more for a positive one over long times and less for a negative
        one. NaN when fewer than two windows fit four times into the train.

    Raises
    ------
    ValueError
        If ``min_window`` is below 3.
    """
    if min_window < 3:
        raise ValueError(f"min_window must be at least 3, got {min_window}")
    x = binary_train.astype(np.float64)
    n = x.size
    if n < 4 * min_window:
        return float("nan")
    y = np.cumsum(x - x.mean())
    scales = []
    flucts = []
    s = min_window
    while s <= n // 4:
        scales.append(s)
        n_seg = n // s
        f2 = 0.0
        for seg in range(n_seg):
            chunk = y[seg * s : (seg + 1) * s]
            t = np.arange(s, dtype=np.float64)
            coeffs = np.polyfit(t, chunk, 1)
            trend = np.polyval(coeffs, t)
            f2 += np.mean((chunk - trend) ** 2)
        f2 /= n_seg
        flucts.append(np.sqrt(f2))
        # int(1.5 * s) is above s for every s of 2 and more.
        s = int(s * 1.5)
    if len(scales) < 2:
        return float("nan")
    log_s = np.log(np.array(scales, dtype=np.float64))
    log_f = np.log(np.array(flucts, dtype=np.float64) + 1e-30)
    coeffs = np.polyfit(log_s, log_f, 1)
    return float(coeffs[0])


def allan_factor(
    binary_train: np.ndarray[Any, Any], dt: float = 0.001, n_scales: int = 10
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Allan factor for spike trains. Allan 1966, adapted for point processes.

    Returns (af_values, window_sizes_s). AF > 1 indicates fractal clustering.
    """
    n = binary_train.size
    max_w = n // 4
    if max_w < 2:
        return np.array([]), np.array([])
    windows = np.unique(np.logspace(np.log10(2), np.log10(max_w), n_scales).astype(int))
    af = np.zeros(len(windows))
    for i, w in enumerate(windows):
        # Every window w comes from logspace(2, max_w) with max_w = n // 4, so
        # w <= n // 4 and n_bins = n // w >= n // (n // 4) >= 4 > 2 for all n;
        # the count-array always has enough bins to difference.
        n_bins = n // w
        counts = binary_train[: n_bins * w].reshape(n_bins, w).sum(axis=1).astype(np.float64)
        diffs = np.diff(counts)
        mean_count = counts.mean()
        if mean_count == 0:
            af[i] = float("nan")
        else:
            af[i] = np.mean(diffs**2) / (2.0 * mean_count)
    return af, windows * dt


def rescaled_range(binary_train: np.ndarray[Any, Any], min_window: int = 10) -> float:
    """Return the Hurst exponent of a rescaled range analysis (Hurst 1951).

    In each window the range of the sum of the deviations from its mean is divided by its standard
    deviation. The exponent is the slope of the logarithm of the mean of these quotients against
    that of the window. The windows grow from ``min_window`` steps by half to half of the train.

    Parameters
    ----------
    binary_train : np.ndarray[Any, Any]
        Spike train, one entry per time step.
    min_window : int, default=10
        Steps of the smallest window, 1 or more. Windows of one step have no spread and do not
        count.

    Returns
    -------
    float
        Near 0.5 without correlation; short windows raise it. NaN for a train of fewer than four of
        the smallest windows or without spread.

    Raises
    ------
    ValueError
        If ``min_window`` is below 1.
    """
    if min_window < 1:
        raise ValueError(f"min_window must be at least 1, got {min_window}")
    x = binary_train.astype(np.float64)
    n = x.size
    if n < 4 * min_window:
        return float("nan")
    scales = []
    rs_vals = []
    s = min_window
    while s <= n // 2:
        n_seg = n // s
        rs_seg = []
        for seg in range(n_seg):
            chunk = x[seg * s : (seg + 1) * s]
            mean_c = chunk.mean()
            y = np.cumsum(chunk - mean_c)
            r = y.max() - y.min()
            std_c = chunk.std()
            if std_c > 0:
                rs_seg.append(r / std_c)
        if rs_seg:
            scales.append(s)
            rs_vals.append(np.mean(rs_seg))
        # Guarantee a strictly increasing scale: int(1.5*s) stalls at s only for
        # s == 1 (size-1 segments yield zero variance and no R/S sample), which
        # would otherwise loop forever, so force at least a unit step.
        prev_s = s
        s = int(s * 1.5)
        if s <= prev_s:
            s = prev_s + 1
    if len(scales) < 2:
        return float("nan")
    log_s = np.log(np.array(scales, dtype=np.float64))
    log_rs = np.log(np.array(rs_vals, dtype=np.float64) + 1e-30)
    coeffs = np.polyfit(log_s, log_rs, 1)
    return float(coeffs[0])


def complexity_pdf(
    binary_train: np.ndarray[Any, Any], dt: float = 0.001, bins: int = 20
) -> np.ndarray[Any, Any]:
    """Return the histogram of the inter-spike intervals as a probability density.

    Parameters
    ----------
    binary_train : np.ndarray[Any, Any]
        Binary spike train.
    dt : float, default=0.001
        Length of one step in seconds.
    bins : int, default=20
        Number of bins between the shortest and the longest interval.

    Returns
    -------
    np.ndarray[Any, Any]
        Density in 1/s, one value per bin. Empty when the train does not have two different
        intervals.

    Raises
    ------
    ValueError
        If ``bins`` is below 1 or ``dt`` is not positive.
    """
    if dt <= 0:
        raise ValueError(f"dt must be positive, got {dt}")
    # In seconds, rounding would divide equal intervals at the edge of a bin between two bins.
    intervals = isi(binary_train, 1.0)
    if intervals.size < 2 or intervals.min() == intervals.max():
        return np.array([], dtype=np.float64)
    return np.asarray(np.histogram(intervals, bins=bins, density=True)[0] / dt)


def optimal_bin_width(binary_train: np.ndarray[Any, Any], dt: float = 0.001) -> float:
    """Return the bin width with which a histogram of the spikes follows the rate best.

    The recording is divided into 2, 3, 4, ... equal bins. From the mean ``k`` and the variance
    ``v`` of the spikes in them follows the cost of the width ``w``, an estimate of the squared
    error of the histogram up to a constant, and the width with the lowest cost is returned::

        C(w) = (2 k - v) / w^2

    (Shimazaki & Shinomoto 2007, doi:10.1162/neco.2007.19.6.1503, algorithm 1 for one train). The
    method takes the spikes for a Poisson process with a rate that varies.

    Parameters
    ----------
    binary_train : np.ndarray[Any, Any]
        Binary spike train.
    dt : float, default=0.001
        Length of one step in seconds.

    Returns
    -------
    float
        Width in seconds, a whole number of steps. The steps that do not fill the last bin are not
        used. The largest width, half of the recording, says that the train is too short to show
        a change of its rate. NaN with fewer than two spikes.
    """
    if spike_times(binary_train, dt).size < 2:
        return float("nan")
    n = binary_train.size
    widths = np.unique(n // np.arange(2, n + 1))
    spikes_before = np.concatenate(([0], np.cumsum(binary_train > 0)))
    costs = []
    for width in widths:
        counts = np.diff(spikes_before[::width])
        costs.append((2.0 * counts.mean() - counts.var()) / width**2)
    return float(widths[np.argmin(costs)] * dt)


def optimal_kernel_bandwidth(binary_train: np.ndarray[Any, Any], dt: float = 0.001) -> float:
    """Return the bandwidth of a Gaussian kernel for the density of the inter-spike intervals.

    Silverman's rule of thumb (Silverman 1986) for ``N`` intervals::

        h = 0.9 min(standard deviation, interquartile range / 1.34) N^(-1/5)

    Parameters
    ----------
    binary_train : np.ndarray[Any, Any]
        Binary spike train.
    dt : float, default=0.001
        Length of one step in seconds.

    Returns
    -------
    float
        Bandwidth in seconds. The standard deviation alone counts when the interquartile range is
        zero. NaN when the train does not have two different intervals.
    """
    # In seconds, rounding would give a regular train a spread.
    intervals = isi(binary_train, 1.0)
    if intervals.size < 2 or intervals.min() == intervals.max():
        return float("nan")
    std = intervals.std()
    q75, q25 = np.percentile(intervals, [75, 25])
    spread = min(std, (q75 - q25) / 1.34) if q75 > q25 else std
    return float(0.9 * spread * intervals.size ** (-0.2) * dt)
