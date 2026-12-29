# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Phi estimation for Integrated Information Theory

"""Integrated information of a time series after Barrett and Seth (2011).

Integrated information is what the present state of a whole system tells about its past
beyond what its parts tell about their own past. ``phi_star`` computes the measure that
Barrett and Seth (2011), doi:10.1371/journal.pcbi.1001052, define for stationary time series
under the Gaussian assumption. They write it ``Phi_E``. The name ``Phi*`` also belongs to
another measure, by Oizumi et al. (2016), doi:10.1371/journal.pcbi.1004654, which this module
does not compute.

Mutual information is a difference of log-determinants of covariances. They come from Cholesky
factors, because the determinants themselves underflow for many channels. NumPy, Rust, Julia,
Go and Mojo run the same computation.

    from sc_neurocore.analysis.phi_estimation import phi_star

    phi = phi_star(counts, tau=1)  # counts: (n_channels, n_timesteps)
"""

from __future__ import annotations

import ctypes as _ctypes
import importlib as _importlib
import math
import os as _os
from pathlib import Path as _Path
from typing import Any

import numpy as np

from sc_neurocore.accel.batch_status import check_batch_status


def _accel_path(*parts: str) -> str:
    """Absolute path to a backend asset under the ``accel`` tree."""
    root = _os.path.dirname(_os.path.dirname(__file__))
    return _os.path.join(root, "accel", *parts)


_JITTER = 1e-10
_MOST_CHANNELS = 32


def _logdet_spd(a: np.ndarray[Any, Any]) -> float:
    """Natural log-determinant from a Cholesky factor, NaN unless ``a`` is positive definite."""
    try:
        chol = np.linalg.cholesky(a)
    except np.linalg.LinAlgError:
        return math.nan
    return 2.0 * float(np.sum(np.log(np.diag(chol))))


def _covariance(rows: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """Unbiased covariance of the rows with ``1e-10`` added to every variance."""
    return np.atleast_2d(np.cov(rows)) + _JITTER * np.eye(rows.shape[0])


def _information(
    cov: np.ndarray[Any, Any], x: np.ndarray[Any, Any], y: np.ndarray[Any, Any]
) -> float:
    """Gaussian mutual information (nats) between the rows ``x`` and ``y`` of a covariance."""
    both = np.concatenate([x, y])
    logdets = [_logdet_spd(cov[np.ix_(rows, rows)]) for rows in (x, y, both)]
    return 0.5 * (logdets[0] + logdets[1] - logdets[2])


def _gaussian_mi(x: np.ndarray[Any, Any], y: np.ndarray[Any, Any]) -> float:
    """Gaussian mutual information ``0.5 (log|Cov_X| + log|Cov_Y| - log|Cov_XY|)`` of two blocks."""
    rows = np.arange(x.shape[0] + y.shape[0])
    return _information(_covariance(np.vstack([x, y])), *np.split(rows, [x.shape[0]]))


def _entropy(cov: np.ndarray[Any, Any], part: np.ndarray[Any, Any]) -> float:
    """Differential entropy (nats) of a Gaussian with the covariance of the rows ``part``."""
    logdet = _logdet_spd(cov[np.ix_(part, part)])
    return 0.5 * (len(part) * math.log(2.0 * math.pi * math.e) + logdet)


def _phi_star_python(data: np.ndarray[Any, Any], tau: int) -> float:
    """NumPy reference of :func:`phi_star`; NaN where a part has no entropy above zero."""
    n = data.shape[0]
    past, future = data[:, :-tau], data[:, tau:]
    lagged, own = _covariance(np.vstack([past, future])), _covariance(data)
    whole = _gaussian_mi(past, future)

    channels = np.arange(n)
    smallest, weakest = math.inf, math.nan
    for cut in range(1, 2 ** (n - 1)):
        # Bit c - 1 of the cut puts channel c into the second part; channel 0 stays in the first.
        second = (2 * cut >> channels) & 1 == 1
        parts = (channels[~second], channels[second])
        phi = whole - sum(_information(lagged, part, part + n) for part in parts)
        # Two channels have a single cut, which needs no scale.
        scale = float(np.min([_entropy(own, part) for part in parts])) if n > 2 else 1.0
        if math.isnan(phi) or not scale > 0.0:
            return math.nan
        if phi / scale < smallest:
            smallest, weakest = phi / scale, phi
    return max(0.0, weakest)


def _load_rust_phi() -> Any | None:
    """Return the Rust ``phi_star`` entry point, or ``None`` when absent."""
    try:
        return _importlib.import_module("sc_neurocore_engine").py_phi_star
    except (ImportError, AttributeError):
        return None


# Rust acceleration backend — probed at import (the wheel import is cheap).
_rust_phi: Any | None = _load_rust_phi()

# Julia / Go / Mojo backends — loaded lazily on first explicit request.
_julia_phi: Any | None = None
_go_phi_lib: Any | None = None
_mojo_phi_lib: Any | None = None


def _ensure_julia_phi() -> bool:
    """Lazy-load the Julia Phi module, returning ``True`` when available."""
    from sc_neurocore.accel.julia.kernel import JuliaKernel

    global _julia_phi
    if _julia_phi is None:
        source = _Path(_accel_path("julia", "analysis", "phi_estimation.jl"))
        try:
            _julia_phi = JuliaKernel(source, "PhiAccel").require()
        except (ImportError, FileNotFoundError):
            return False
    return True


def _ensure_go_phi() -> bool:
    """Lazy-load the Go Phi c-shared library, returning ``True`` when available."""
    global _go_phi_lib
    if _go_phi_lib is not None:
        return True
    so_path = _accel_path("go", "phi", "libphi.so")
    if not _os.path.isfile(so_path):
        return False
    try:
        lib = _ctypes.CDLL(so_path)
    except OSError:
        return False
    fn = getattr(lib, "phi_star_c", None)
    if fn is None:
        return False
    fn.argtypes = [_ctypes.POINTER(_ctypes.c_double)] + [_ctypes.c_int] * 3
    fn.restype = _ctypes.c_double
    _go_phi_lib = lib
    return True


def _ensure_mojo_phi() -> bool:
    """Lazy-load the Mojo Phi shared library, returning ``True`` when available."""
    from sc_neurocore.accel.mojo.native_library import load_mojo_library

    global _mojo_phi_lib
    if _mojo_phi_lib is not None:
        return True
    so_path = _accel_path("mojo", "kernels", "libphi.so")
    if not _os.path.isfile(so_path):
        return False
    try:
        lib = load_mojo_library(so_path)
    except OSError:
        return False
    fn = getattr(lib, "phi_star_c", None)
    if fn is None:
        return False
    fn.argtypes = [_ctypes.c_int64] * 5
    fn.restype = _ctypes.c_int64
    _mojo_phi_lib = lib
    return True


def _run_rust_phi(data: np.ndarray[Any, Any], tau: int) -> float:
    """Dispatch Phi* to the Rust engine."""
    assert _rust_phi is not None
    return float(_rust_phi(np.ascontiguousarray(data, dtype=np.float64), int(tau)))


def _run_julia_phi(data: np.ndarray[Any, Any], tau: int) -> float:
    """Dispatch Phi* to the Julia backend."""
    assert _julia_phi is not None
    return float(_julia_phi.phi_star(np.ascontiguousarray(data, dtype=np.float64), int(tau)))


def _run_go_phi(data: np.ndarray[Any, Any], tau: int) -> float:
    """Dispatch Phi* to the Go c-shared backend."""
    assert _go_phi_lib is not None
    n_channels, n_timesteps = data.shape
    buf = np.ascontiguousarray(data, dtype=np.float64).reshape(-1)
    ptr = buf.ctypes.data_as(_ctypes.POINTER(_ctypes.c_double))
    return float(_go_phi_lib.phi_star_c(ptr, n_channels, n_timesteps, int(tau)))


def _run_mojo_phi(data: np.ndarray[Any, Any], tau: int) -> float:
    """Dispatch Phi* to the Mojo c-shared backend (raw ``int64`` addresses)."""
    assert _mojo_phi_lib is not None
    n_channels, n_timesteps = data.shape
    buf = np.ascontiguousarray(data, dtype=np.float64).reshape(-1)
    out = np.zeros(1, dtype=np.float64)
    check_batch_status(
        "phi_star_c",
        _mojo_phi_lib.phi_star_c(
            buf.ctypes.data, n_channels, n_timesteps, int(tau), out.ctypes.data
        ),
    )
    return float(out[0])


def _phi_star_dispatch(data: np.ndarray[Any, Any], tau: int, backend: str) -> float:
    """Run Phi* on the requested backend; ``auto`` takes the Rust engine, or else NumPy."""
    if backend not in ("auto", "python", "rust", "julia", "go", "mojo"):
        raise ValueError(f"Phi backend {backend!r} is not available")
    if backend in ("auto", "rust") and _rust_phi is not None:
        return _run_rust_phi(data, tau)
    if backend == "rust":
        raise RuntimeError("Rust Phi backend is not available in this environment")
    if backend == "julia":
        if not _ensure_julia_phi():
            raise RuntimeError("Julia Phi backend is not available")
        return _run_julia_phi(data, tau)
    if backend == "go":
        if not _ensure_go_phi():
            raise RuntimeError("Go Phi backend is not available")
        return _run_go_phi(data, tau)
    if backend == "mojo":
        if not _ensure_mojo_phi():
            raise RuntimeError("Mojo Phi backend is not available")
        return _run_mojo_phi(data, tau)
    return _phi_star_python(data, tau)


def phi_star(data: np.ndarray[Any, Any], tau: int = 1, backend: str = "auto") -> float:
    """Compute the integrated information of a time series (Barrett & Seth, 2011).

    A cut divides the channels into two parts. It loses the information
    ``phi(cut) = I(past; present) - sum_k I(past_k; present_k)`` between the states of the
    whole system ``tau`` steps apart, less the same information within the two parts. All
    cuts are compared by ``phi(cut) / K(cut)``, where ``K`` is the smaller entropy of the two
    parts, and the result is ``phi`` of the cut with the smallest ratio (equations 0.28 to
    0.34 of the paper). A system whose parts do not influence each other gives 0, whatever the
    order of its channels.

    Every information and entropy is that of a Gaussian with the covariance of the data. The
    entropy depends on the unit of the data, so the choice of the cut does too. Data in which a
    part has no entropy above zero are refused when there are more than two channels: one
    channel needs a variance above ``1 / (2 pi e) = 0.0585``.

    Parameters
    ----------
    data : np.ndarray[Any, Any]
        Spike counts or continuous signals, shape ``(n_channels, n_timesteps)``, with at most
        32 channels. There are ``2 ** (n_channels - 1) - 1`` cuts, so every channel doubles
        the time.
    tau : int, default=1
        Number of steps between the past and the present state.
    backend : str, default="auto"
        ``"python"``, ``"rust"``, ``"julia"``, ``"go"`` or ``"mojo"``; ``"auto"`` takes the Rust
        engine where it is installed and NumPy otherwise.

    Returns
    -------
    float
        Integrated information (nats). It is 0 for fewer than two channels, for
        ``2 * tau`` steps or fewer, for a channel that does not vary, and where the parts tell
        more than the whole.

    Raises
    ------
    ValueError
        ``tau`` is below one, a value is not finite, there are more than 32 channels, the
        entropy of a part is not above zero, or the backend is unknown.
    """
    arr = np.ascontiguousarray(data, dtype=np.float64)
    n, n_timesteps = arr.shape
    if tau < 1:
        raise ValueError(f"tau must be a positive integer, got {tau}")
    if not np.isfinite(arr).all():
        raise ValueError("the data must hold finite numbers")
    if n > _MOST_CHANNELS:
        raise ValueError(f"at most {_MOST_CHANNELS} channels can be cut in every way, got {n}")
    if n < 2 or 2 * tau >= n_timesteps or (arr == arr[:, :1]).all(axis=1).any():
        return 0.0
    phi = _phi_star_dispatch(arr, int(tau), backend)
    if math.isnan(phi):
        raise ValueError(
            "the entropy of a part is not above zero, so the cuts cannot be compared: take "
            "larger units or wider bins, and leave out channels that repeat others"
        )
    return phi


def phi_from_spike_trains(
    spikes: np.ndarray[Any, Any], bin_size: int = 10, tau: int = 1, backend: str = "auto"
) -> float:
    """Compute the integrated information of spike trains from their counts in bins.

    Parameters
    ----------
    spikes : np.ndarray[Any, Any]
        Binary trains, shape ``(n_neurons, n_timesteps)``.
    bin_size : int, default=10
        Number of time steps per bin. Steps after the last whole bin are left out.
    tau : int, default=1
        Number of bins between the past and the present state.
    backend : str, default="auto"
        See :func:`phi_star`.

    Returns
    -------
    float
        :func:`phi_star` of the counts (nats), 0 with fewer than ``2 * tau + 2`` bins. Rare
        spikes in narrow bins are refused there, because their counts hardly vary.
    """
    n_neurons, n_steps = spikes.shape
    n_bins = n_steps // bin_size
    if n_bins < 2 * tau + 2:
        return 0.0

    binned = np.zeros((n_neurons, n_bins), dtype=np.float64)
    for b in range(n_bins):
        binned[:, b] = spikes[:, b * bin_size : (b + 1) * bin_size].sum(axis=1)

    return phi_star(binned, tau=tau, backend=backend)
