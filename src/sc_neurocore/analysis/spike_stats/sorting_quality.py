# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Spike sorting quality metrics

"""Spike sorting quality metrics.

``isolation_distance`` (Harris et al. 2001) and ``l_ratio`` (Schmitzer-Torbert et
al. 2005) share one kernel: the squared Mahalanobis distance ``(x-μ)ᵀ Σ⁻¹ (x-μ)``
is evaluated through the Cholesky factor of the regularised cluster covariance
``Σ = L Lᵀ`` (solving ``L z = x-μ`` and summing ``z²``) and ``Σ`` is never
inverted. The kernel exists in NumPy, Rust, Julia, Go and Mojo, selected via
``backend=``.
"""

from __future__ import annotations

import ctypes as _ctypes
import importlib as _importlib
import os as _os
from pathlib import Path as _Path
from typing import Any

import numpy as np
from scipy.linalg import solve_triangular
from scipy.ndimage import gaussian_filter1d
from scipy.special import chdtrc

from sc_neurocore.accel.batch_status import check_batch_status

from .basic import isi, spike_times

#: Width of the Gaussian that smooths the amplitude histogram, in bins.
_AMPLITUDE_SMOOTHING = 3.0


def _accel_path(*parts: str) -> str:
    """Absolute path to a backend asset under the ``accel`` tree."""
    root = _os.path.dirname(_os.path.dirname(_os.path.dirname(__file__)))
    return _os.path.join(root, "accel", *parts)


def _cluster_mahalanobis_sq(
    cluster: np.ndarray[Any, Any], noise: np.ndarray[Any, Any]
) -> np.ndarray[Any, Any]:
    """Squared Mahalanobis distances of each ``noise`` row from the cluster mean.

    The cluster covariance ``Σ`` is the unbiased (``ddof=1``) feature covariance
    with a ``1e-8`` diagonal jitter, so it is SPD. The quadratic form
    ``(x-μ)ᵀ Σ⁻¹ (x-μ)`` is computed from the Cholesky factor ``Σ = L Lᵀ`` via a
    triangular solve ``L z = (x-μ)`` followed by ``Σ z²``; ``Σ`` is never
    inverted explicitly.
    """
    mu = cluster.mean(axis=0)
    cov = np.cov(cluster.T)
    if cov.ndim < 2:
        cov = np.atleast_2d(cov)
    cov = cov + 1e-8 * np.eye(cov.shape[0])
    chol = np.linalg.cholesky(cov)  # lower L
    diff = (noise - mu).T  # (d, n_noise)
    z = solve_triangular(chol, diff, lower=True)
    mah_sq: np.ndarray[Any, Any] = np.einsum("ij,ij->j", z, z)
    return mah_sq


def _isolation_distance_python(cluster: np.ndarray[Any, Any], noise: np.ndarray[Any, Any]) -> float:
    """NumPy reference for :func:`isolation_distance` (inputs pre-validated)."""
    n_c = cluster.shape[0]
    mah = np.sort(_cluster_mahalanobis_sq(cluster, noise))
    # Inputs are pre-validated (n_noise >= n_cluster), so the n_cluster-th
    # smallest squared Mahalanobis distance always exists.
    return float(mah[n_c - 1])


def _l_ratio_python(cluster: np.ndarray[Any, Any], noise: np.ndarray[Any, Any]) -> float:
    """NumPy reference for :func:`l_ratio` (inputs pre-validated)."""
    n_c, d = cluster.shape
    return float(chdtrc(d, _cluster_mahalanobis_sq(cluster, noise)).sum() / n_c)


def _load_rust_metric(name: str) -> Any | None:
    """Return a Rust sorting-quality entry point, or ``None`` when absent."""
    try:
        return getattr(_importlib.import_module("sc_neurocore_engine"), name)
    except (ImportError, AttributeError):
        return None


# Rust acceleration backends — probed at import (the wheel import is cheap).
_rust_isolation: Any | None = _load_rust_metric("py_isolation_distance")
_rust_l_ratio: Any | None = _load_rust_metric("py_l_ratio")

# Julia / Go / Mojo backends — loaded lazily on first explicit request.
_julia_sq: Any | None = None
_go_sq_lib: Any | None = None
_mojo_sq_lib: Any | None = None


def _ensure_julia_sq() -> bool:
    """Lazy-load the Julia sorting-quality module, ``True`` when available."""
    from sc_neurocore.accel.julia.kernel import JuliaKernel

    global _julia_sq
    if _julia_sq is None:
        source = _Path(_accel_path("julia", "analysis", "sorting_quality.jl"))
        try:
            _julia_sq = JuliaKernel(source, "SortingQualityAccel").require()
        except (ImportError, FileNotFoundError):
            return False
    return True


def _ensure_go_sq() -> bool:
    """Lazy-load the Go sorting-quality c-shared library, ``True`` when available."""
    global _go_sq_lib
    if _go_sq_lib is not None:
        return True
    so_path = _accel_path("go", "sorting_quality", "libsorting_quality.so")
    if not _os.path.isfile(so_path):
        return False
    try:
        lib = _ctypes.CDLL(so_path)
    except OSError:
        return False
    iso = getattr(lib, "isolation_distance_c", None)
    lr = getattr(lib, "l_ratio_c", None)
    if iso is None or lr is None:
        return False
    sig = [
        _ctypes.POINTER(_ctypes.c_double),
        _ctypes.c_int,
        _ctypes.POINTER(_ctypes.c_double),
        _ctypes.c_int,
        _ctypes.c_int,
    ]
    for fn in (iso, lr):
        fn.argtypes = sig
        fn.restype = _ctypes.c_double
    _go_sq_lib = lib
    return True


def _ensure_mojo_sq() -> bool:
    """Lazy-load the Mojo sorting-quality shared library, ``True`` when available."""
    from sc_neurocore.accel.mojo.native_library import load_mojo_library

    global _mojo_sq_lib
    if _mojo_sq_lib is not None:
        return True
    so_path = _accel_path("mojo", "kernels", "libsorting_quality.so")
    if not _os.path.isfile(so_path):
        return False
    try:
        lib = load_mojo_library(so_path)
    except OSError:
        return False
    iso = getattr(lib, "isolation_distance_c", None)
    lr = getattr(lib, "l_ratio_c", None)
    if iso is None or lr is None:
        return False
    for fn in (iso, lr):
        fn.argtypes = [_ctypes.c_int64] * 6
        fn.restype = _ctypes.c_int64
    _mojo_sq_lib = lib
    return True


def _run_go_metric(fn: Any, cluster: np.ndarray[Any, Any], noise: np.ndarray[Any, Any]) -> float:
    """Dispatch a sorting-quality metric to the Go c-shared backend."""
    n_c, d = cluster.shape
    n_noise = noise.shape[0]
    cbuf = np.ascontiguousarray(cluster, dtype=np.float64).reshape(-1)
    nbuf = np.ascontiguousarray(noise, dtype=np.float64).reshape(-1)
    cptr = cbuf.ctypes.data_as(_ctypes.POINTER(_ctypes.c_double))
    nptr = nbuf.ctypes.data_as(_ctypes.POINTER(_ctypes.c_double))
    return float(fn(cptr, n_c, nptr, n_noise, d))


def _run_mojo_metric(fn: Any, cluster: np.ndarray[Any, Any], noise: np.ndarray[Any, Any]) -> float:
    """Dispatch a sorting-quality metric to the Mojo backend (raw ``int64`` addresses)."""
    n_c, d = cluster.shape
    n_noise = noise.shape[0]
    cbuf = np.ascontiguousarray(cluster, dtype=np.float64).reshape(-1)
    nbuf = np.ascontiguousarray(noise, dtype=np.float64).reshape(-1)
    out = np.zeros(1, dtype=np.float64)
    check_batch_status(
        fn.__name__, fn(cbuf.ctypes.data, n_c, nbuf.ctypes.data, n_noise, d, out.ctypes.data)
    )
    return float(out[0])


_SQ_BACKENDS = ("auto", "python", "rust", "julia", "go", "mojo")


def _sq_dispatch(
    metric: str,
    cluster: np.ndarray[Any, Any],
    noise: np.ndarray[Any, Any],
    backend: str,
) -> float:
    """Run a Mahalanobis sorting-quality metric on the requested backend.

    ``metric`` is ``"isolation_distance"`` or ``"l_ratio"``. Every backend shares
    the Cholesky-solve kernel and agrees with the NumPy reference up to
    floating-point round-off. ``auto`` prefers the Rust engine when present and
    falls back to the NumPy reference; Julia, Go and Mojo run on request.
    """
    if backend not in _SQ_BACKENDS:
        raise ValueError(f"sorting-quality backend {backend!r} is not available")

    rust = _rust_isolation if metric == "isolation_distance" else _rust_l_ratio
    if backend in ("auto", "rust") and rust is not None:
        return float(rust(cluster, noise))
    if backend == "rust":
        raise RuntimeError("Rust sorting-quality backend is not available in this environment")
    if backend == "julia":
        if not _ensure_julia_sq():
            raise RuntimeError("Julia sorting-quality backend is not available")
        return float(getattr(_julia_sq, metric)(cluster, noise))
    if backend == "go":
        if not _ensure_go_sq():
            raise RuntimeError("Go sorting-quality backend is not available")
        return _run_go_metric(getattr(_go_sq_lib, f"{metric}_c"), cluster, noise)
    if backend == "mojo":
        if not _ensure_mojo_sq():
            raise RuntimeError("Mojo sorting-quality backend is not available")
        return _run_mojo_metric(getattr(_mojo_sq_lib, f"{metric}_c"), cluster, noise)
    if metric == "isolation_distance":
        return _isolation_distance_python(cluster, noise)
    return _l_ratio_python(cluster, noise)


def isolation_distance(
    cluster: np.ndarray[Any, Any], noise: np.ndarray[Any, Any], backend: str = "auto"
) -> float:
    """Compute the isolation distance of a cluster (Harris et al. 2001).

    It is the squared Mahalanobis distance from the cluster centre to the ``n_cluster``-th nearest
    noise spike, the radius within which there are as many noise spikes as cluster spikes.

    Parameters
    ----------
    cluster : np.ndarray[Any, Any]
        Features of the cluster, shape ``(n_cluster, n_features)``.
    noise : np.ndarray[Any, Any]
        Features of all other spikes, shape ``(n_noise, n_features)``.
    backend : str, default='auto'
        ``"auto"`` takes the Rust engine where it is installed and NumPy elsewhere; ``"python"``,
        ``"rust"``, ``"julia"``, ``"go"`` and ``"mojo"`` ask for one implementation. An unknown
        name ends in a ``ValueError``, one that is not installed in a ``RuntimeError``.

    Returns
    -------
    float
        Squared distance; ``nan`` for fewer than two cluster spikes or fewer noise spikes than
        cluster spikes.
    """
    cluster = np.ascontiguousarray(cluster, dtype=np.float64)
    noise = np.ascontiguousarray(noise, dtype=np.float64)
    n_c = cluster.shape[0]
    if n_c < 2 or noise.shape[0] < n_c:
        return float("nan")
    return _sq_dispatch("isolation_distance", cluster, noise, backend)


def l_ratio(
    cluster: np.ndarray[Any, Any], noise: np.ndarray[Any, Any], backend: str = "auto"
) -> float:
    """Compute the L-ratio of a cluster (Schmitzer-Torbert et al. 2005).

    ``L = sum(1 - F(D_i^2)) / n_cluster`` over the noise spikes ``i``, where ``D_i^2`` is the
    squared Mahalanobis distance from the cluster centre and ``F`` the chi-squared distribution
    with ``n_features`` degrees of freedom. Each term is the probability that a spike of a normal
    cluster lies at least that far out, so a well isolated cluster has a small ratio.

    Parameters
    ----------
    cluster : np.ndarray[Any, Any]
        Features of the cluster, shape ``(n_cluster, n_features)``.
    noise : np.ndarray[Any, Any]
        Features of all other spikes, shape ``(n_noise, n_features)``.
    backend : str, default='auto'
        Implementation to run, see :func:`isolation_distance`.

    Returns
    -------
    float
        Ratio of zero or more; it exceeds 1 when many noise spikes lie inside the cluster. ``nan``
        for fewer than two cluster spikes or without noise spikes.

    References
    ----------
    Schmitzer-Torbert N. et al., "Quantitative measures of cluster quality for use in extracellular
    recordings", Neuroscience 131 (2005) 1-11, doi:10.1016/j.neuroscience.2004.09.066.
    """
    cluster = np.ascontiguousarray(cluster, dtype=np.float64)
    noise = np.ascontiguousarray(noise, dtype=np.float64)
    n_c = cluster.shape[0]
    if n_c < 2 or noise.shape[0] == 0:
        return float("nan")
    return _sq_dispatch("l_ratio", cluster, noise, backend)


def silhouette_score(features: np.ndarray[Any, Any], labels: np.ndarray[Any, Any]) -> float:
    """Compute the mean silhouette of labelled points (Rousseeuw 1987).

    ``s = (b - a) / max(a, b)`` with ``a`` the mean distance to the other points of the own cluster
    and ``b`` the smallest mean distance to the points of another cluster. A point that is alone in
    its cluster has ``s = 0``.

    Parameters
    ----------
    features : np.ndarray[Any, Any]
        Points, shape ``(n_points, n_features)``.
    labels : np.ndarray[Any, Any]
        Cluster of each point.

    Returns
    -------
    float
        Mean over all points, between -1 and 1; 0 for fewer than two points or clusters.

    References
    ----------
    Rousseeuw P. J., "Silhouettes: a graphical aid to the interpretation and validation of cluster
    analysis", J. Comput. Appl. Math. 20 (1987) 53-65, doi:10.1016/0377-0427(87)90125-7.
    """
    n = features.shape[0]
    if n < 2:
        return 0.0
    classes = np.unique(labels)
    if len(classes) < 2:
        return 0.0
    scores = np.zeros(n)
    for i in range(n):
        distances = np.sqrt(np.sum((features - features[i]) ** 2, axis=1))
        own = labels == labels[i]
        if own.sum() == 1:
            continue
        a_i = distances[own].sum() / (own.sum() - 1)
        b_i = min(distances[labels == c].mean() for c in classes if c != labels[i])
        scores[i] = (b_i - a_i) / max(a_i, b_i, 1e-30)
    return float(scores.mean())


def d_prime(cluster_a: np.ndarray[Any, Any], cluster_b: np.ndarray[Any, Any]) -> float:
    """Compute the sensitivity index d' between two clusters.

    The points are projected on the line through the two cluster means, and
    ``d' = |m_a - m_b| / sqrt((s_a^2 + s_b^2) / 2)`` with the means and variances of the projections
    (Green and Swets 1966). Quality metrics that project on the axis of a linear discriminant give
    a larger value when the features are correlated.

    Parameters
    ----------
    cluster_a : np.ndarray[Any, Any]
        Points of one cluster, shape ``(n_a, n_features)``.
    cluster_b : np.ndarray[Any, Any]
        Points of the other cluster, shape ``(n_b, n_features)``.

    Returns
    -------
    float
        Distance in standard deviations; 0 for equal means and infinite for different means without
        any spread along the line. NaN when a cluster has no points.
    """
    if not (cluster_a.size and cluster_b.size):
        return float("nan")
    mu_a = cluster_a.mean(axis=0)
    mu_b = cluster_b.mean(axis=0)
    direction = mu_b - mu_a
    distance = float(np.linalg.norm(direction))
    if distance < 1e-30:
        return 0.0
    direction = direction / distance
    variance = 0.5 * ((cluster_a @ direction).var() + (cluster_b @ direction).var())
    pooled_std = float(np.sqrt(variance))
    return distance / pooled_std if pooled_std > 1e-30 else float("inf")


def isi_violation_rate(
    binary_train: np.ndarray[Any, Any], dt: float = 0.001, refractory_ms: float = 1.5
) -> float:
    """Compute the fraction of inter-spike intervals that are shorter than the refractory period.

    It is the raw fraction. The share of foreign spikes that Hill et al. (2011) estimate from the
    same intervals also needs the firing rate and the length of the recording.

    Parameters
    ----------
    binary_train : np.ndarray[Any, Any]
        Spike train; a positive sample is a spike.
    dt : float, default=0.001
        Time step (s).
    refractory_ms : float, default=1.5
        Refractory period (ms); an interval of just this length is no violation.

    Returns
    -------
    float
        Fraction between 0 and 1; 0 for fewer than two spikes.

    Raises
    ------
    ValueError
        If the time step is not above zero.

    References
    ----------
    Hill D. N., Mehta S. B., Kleinfeld D., "Quality metrics to accompany spike sorting of
    extracellular signals", J. Neurosci. 31 (2011) 8699-8705, doi:10.1523/JNEUROSCI.0971-11.2011.
    """
    if not dt > 0.0:
        raise ValueError(f"dt must be above zero, got {dt!r}")
    # Whole steps times dt: a difference of two spike times is off in its last digits.
    intervals = isi(binary_train, 1.0) * dt
    if intervals.size == 0:
        return 0.0
    refractory = refractory_ms / 1000.0
    shorter = (intervals < refractory) & ~np.isclose(intervals, refractory, rtol=1e-9, atol=0.0)
    return float(shorter.mean())


def presence_ratio(binary_train: np.ndarray[Any, Any], n_bins: int = 100) -> float:
    """Compute the fraction of the recording in which a unit fires at all.

    The recording is cut into ``n_bins`` equal parts, and the parts with a spike are counted.

    Parameters
    ----------
    binary_train : np.ndarray[Any, Any]
        Spike train; a positive sample is a spike.
    n_bins : int, default=100
        Number of parts; a train with fewer samples has one part per sample.

    Returns
    -------
    float
        Fraction between 0 and 1; 0 for an empty train.

    Raises
    ------
    ValueError
        If ``n_bins`` is below 1.
    """
    if n_bins < 1:
        raise ValueError(f"n_bins must be at least 1, got {n_bins!r}")
    steps = spike_times(binary_train, 1.0).astype(np.int64)
    if steps.size == 0:
        return 0.0
    occupied = np.unique(steps * n_bins // binary_train.size)
    return occupied.size / min(n_bins, binary_train.size)


def amplitude_cutoff(amplitudes: np.ndarray[Any, Any], bins: int = 100) -> float:
    """Estimate the fraction of spikes that were too small to be detected.

    Hill et al. (2011) fit a normal distribution to the amplitudes and take its part below the
    detection threshold. This function takes the variant without a fit of the Allen Institute's
    ``ecephys_spike_sorting``, which only assumes that the amplitudes are spread symmetrically about
    their mode: the histogram is smoothed with a Gaussian of three bins, the bin above the mode with
    the height of the lowest bin is found, and the area ``m`` from there upwards stands for the part
    that is missing below. The result is ``m / (n + m)`` for the area ``n`` of all detected spikes,
    a share of all spikes as in Hill et al.; the Allen code reports ``m / n``.

    The smoothing blurs a sharp edge and raises the estimate: for normal amplitudes, 10,000 spikes
    and missing parts of 0.05, 0.2 and 0.4 it is 0.07, 0.23 and 0.44 on average with 100 bins, and
    0.06, 0.21 and 0.40 with 500 bins. With fewer than some 1000 spikes 100 bins err less.

    Parameters
    ----------
    amplitudes : np.ndarray[Any, Any]
        Amplitude of each spike, larger for a larger spike.
    bins : int, default=100
        Number of bins of the histogram.

    Returns
    -------
    float
        Fraction between 0 and 0.5; 0.5 means that half of the spikes or more are missing. ``nan``
        for fewer than ten spikes.

    References
    ----------
    Hill D. N., Mehta S. B., Kleinfeld D., "Quality metrics to accompany spike sorting of
    extracellular signals", J. Neurosci. 31 (2011) 8699-8705, doi:10.1523/JNEUROSCI.0971-11.2011.
    """
    if amplitudes.size < 10:
        return float("nan")
    counts, _ = np.histogram(amplitudes, bins=bins)
    height = gaussian_filter1d(counts.astype(np.float64), _AMPLITUDE_SMOOTHING)
    upper = height[np.argmax(height) :]
    missing = upper[np.argmin(np.abs(upper - height[0])) :].sum()
    return float(missing / (height.sum() + missing))


def snr(waveforms: np.ndarray[Any, Any]) -> float:
    """Compute the signal-to-noise ratio of spike waveforms.

    ``SNR = (max(W) - min(W)) / (2 * SD)`` with ``W`` the mean waveform and ``SD`` the standard
    deviation of all samples about ``W``. This is the definition of Suner et al. (2005) as Kelly et
    al. (2007) write it down.

    Parameters
    ----------
    waveforms : np.ndarray[Any, Any]
        Waveforms, shape ``(n_spikes, n_samples)``.

    Returns
    -------
    float
        Ratio of zero or more; infinite for equal waveforms without noise. ``nan`` for fewer than
        two waveforms and for flat ones without noise.

    References
    ----------
    Suner S. et al., "Reliability of signals from a chronically implanted, silicon-based electrode
    array in non-human primate primary motor cortex", IEEE Trans. Neural Syst. Rehabil. Eng. 13
    (2005) 524-541, doi:10.1109/TNSRE.2005.857687.
    Kelly R. C. et al., "Comparison of recordings from microelectrode arrays and single electrodes
    in the visual cortex", J. Neurosci. 27 (2007) 261-264, doi:10.1523/JNEUROSCI.4906-06.2007.
    """
    if waveforms.ndim < 2 or waveforms.shape[0] < 2:
        return float("nan")
    mean_wf = waveforms.mean(axis=0)
    amplitude = float(np.ptp(mean_wf))
    noise_std = float((waveforms - mean_wf).std())
    if noise_std < 1e-30:
        return float("inf") if amplitude > 0.0 else float("nan")
    return amplitude / (2.0 * noise_std)


def nn_hit_rate(cluster: np.ndarray[Any, Any], noise: np.ndarray[Any, Any], k: int = 4) -> float:
    """Compute how many of the nearest neighbours of a cluster's spikes belong to the cluster.

    For each spike of the cluster the share of its ``k`` nearest neighbours that are in the cluster
    too is taken, and the shares are averaged. This is the hit rate of the Allen Institute's
    ``ecephys_spike_sorting``, after the isolation of Chung et al. (2017), who compare two clusters
    at a time with equally many spikes of each. Here a larger noise set lowers the rate.

    Parameters
    ----------
    cluster : np.ndarray[Any, Any]
        Features of the cluster, shape ``(n_cluster, n_features)``.
    noise : np.ndarray[Any, Any]
        Features of all other spikes, shape ``(n_noise, n_features)``.
    k : int, default=4
        Number of neighbours; the spike itself does not count.

    Returns
    -------
    float
        Share between 0 and 1; ``nan`` for ``k`` cluster spikes or fewer.

    Raises
    ------
    ValueError
        If ``k`` is below 1.

    References
    ----------
    Chung J. E. et al., "A fully automated approach to spike sorting", Neuron 95 (2017) 1381-1394,
    doi:10.1016/j.neuron.2017.08.030.
    """
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k!r}")
    n_c = cluster.shape[0]
    if n_c < k + 1:
        return float("nan")
    all_points = np.vstack([cluster, noise])
    in_cluster = np.arange(all_points.shape[0]) < n_c
    shares = np.empty(n_c)
    for i in range(n_c):
        distances = np.sum((all_points - cluster[i]) ** 2, axis=1)
        distances[i] = np.inf
        shares[i] = in_cluster[np.argpartition(distances, k)[:k]].mean()
    return float(shares.mean())


def drift_metric(
    waveforms: np.ndarray[Any, Any], timestamps: np.ndarray[Any, Any], n_bins: int = 10
) -> float:
    """Compute how far the spike amplitude wanders during a recording.

    The spikes are put in order of time and cut into ``n_bins`` parts of equal count, up to one
    spike. With ``m`` the mean amplitudes of the parts, the result is ``(max(m) - min(m)) /
    mean(m)``. It is a measure of this library. Noise alone gives a value above 0, which falls with
    the number of spikes per part.

    Parameters
    ----------
    waveforms : np.ndarray[Any, Any]
        Waveforms, shape ``(n_spikes, n_samples)``; the amplitude is the largest absolute sample.
    timestamps : np.ndarray[Any, Any]
        Time of each spike.
    n_bins : int, default=10
        Number of parts.

    Returns
    -------
    float
        Relative range of zero or more; ``nan`` for fewer spikes than parts.

    Raises
    ------
    ValueError
        If there is not one timestamp per waveform.
    """
    if timestamps.shape[0] != waveforms.shape[0]:
        raise ValueError(
            f"{waveforms.shape[0]} waveforms need as many timestamps, got {timestamps.shape[0]}"
        )
    if waveforms.ndim < 2 or waveforms.shape[0] < n_bins:
        return float("nan")
    amplitudes = np.max(np.abs(waveforms), axis=1)[np.argsort(timestamps, kind="stable")]
    means = np.array([part.mean() for part in np.array_split(amplitudes, n_bins)])
    if means.std() < 1e-30:
        return 0.0
    return float(np.ptp(means) / means.mean())
