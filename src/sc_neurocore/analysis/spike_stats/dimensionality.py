# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Dimensionality reduction for spike train populations

"""Dimensionality reduction for spike train populations.

Principal component analysis, demixed principal component analysis (Kobak et al. 2016)
and factor analysis (Rubin and Thayer 1982) of binned spike counts. Eigenvalues come in
descending order. The sign of an eigenvector is free; here its entry of largest magnitude is
positive, which leaves the sign to rounding only where two entries are equally large. Factor
analysis starts from the principal components and draws no random numbers.

The binned counts are prepared in Python. The computation on that array exists in NumPy,
Rust, Julia, Go and Mojo and is chosen with ``backend=``; ``"auto"`` takes NumPy.
"""

from __future__ import annotations

import ctypes as _ctypes
import importlib as _importlib
import os as _os
from pathlib import Path as _Path
from typing import Any

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from sc_neurocore.accel.batch_status import check_batch_status

from .basic import bin_spike_train

_DimResult = tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]


def _accel_path(*parts: str) -> str:
    """Absolute path to a backend asset under the ``accel`` tree."""
    root = _os.path.dirname(_os.path.dirname(_os.path.dirname(__file__)))
    return _os.path.join(root, "accel", *parts)


def _canonical_sign(components: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """Flip each column so its largest-magnitude entry is positive.

    Eigenvectors are defined only up to sign; fixing the sign by the dominant
    entry makes the projections identical across every backend.
    """
    if components.size == 0:
        return components
    pivot = np.argmax(np.abs(components), axis=0)
    signs = np.sign(components[pivot, np.arange(components.shape[1])])
    signs[signs == 0] = 1.0
    fixed: np.ndarray[Any, Any] = components * signs
    return fixed


# ── binning helpers (shared by the reference and the matrix backends) ──


def _pca_matrix(
    trains: list[np.ndarray[Any, Any]], bin_size: int
) -> tuple[np.ndarray[Any, Any], int, int]:
    """Mean-centred binned count matrix ``(n_neurons, min_bins)`` for PCA / FA.

    Callers guarantee a non-empty train list, and ``bin_spike_train`` always
    yields at least one bin, so ``min_bins`` is always positive here.
    """
    binned = [bin_spike_train(t, bin_size).astype(np.float64) for t in trains]
    min_bins = min(b.size for b in binned)
    mat = np.array([b[:min_bins] for b in binned])
    mat = mat - mat.mean(axis=1, keepdims=True)
    return np.ascontiguousarray(mat), mat.shape[0], min_bins


def _demixed_array(
    trains_by_condition: dict[int, list[np.ndarray[Any, Any]]], bin_size: int
) -> np.ndarray[Any, Any] | None:
    """Binned counts ``(n_neurons, n_conditions, n_bins)``, centred for every neuron.

    Conditions without neurons are left out; ``None`` stands for fewer than two others.
    """
    conditions = [
        [bin_spike_train(t, bin_size).astype(np.float64) for t in trains]
        for _condition, trains in sorted(trains_by_condition.items())
        if trains
    ]
    if len(conditions) < 2:
        return None
    if len({len(binned) for binned in conditions}) > 1:
        raise ValueError(
            "every condition needs the trains of the same neurons, "
            f"got {[len(binned) for binned in conditions]} trains"
        )
    n_bins = min(counts.size for binned in conditions for counts in binned)
    data = np.array([[counts[:n_bins] for counts in binned] for binned in conditions])
    data = data.transpose(1, 0, 2)
    return np.ascontiguousarray(data - data.mean(axis=(1, 2), keepdims=True))


# ── NumPy reference cores (operate on a pre-centred matrix) ────────────


def _pca_from_matrix(mat: np.ndarray[Any, Any], n_components: int) -> _DimResult:
    """PCA of a centred ``(n_neurons, n_bins)`` matrix → ``(projected, explained)``.

    The covariance is the unbiased (``ddof=1``) sample covariance of the already
    mean-centred rows; callers handle the single-neuron case before dispatch.
    """
    _d, t = mat.shape
    cov = mat @ mat.T / max(t - 1, 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1][:n_components]
    components = _canonical_sign(eigvecs[:, order])
    projected = components.T @ mat
    total = eigvals.sum()
    explained = eigvals[order] / total if total > 0 else eigvals[order]
    return projected, explained


def _demixed_from_array(data: np.ndarray[Any, Any], n_components: int) -> _DimResult:
    """Demixed PCA of the condition-dependent part of a centred array.

    With ``A = X_c X^+`` the matrix ``A X (A X)' = X_c X' (X X')^+ X X_c'`` holds the
    singular vectors of ``A X`` as eigenvectors. Directions of ``X`` with less than 1e-10
    of the largest variance do not enter the pseudoinverse.
    """
    n_neurons = data.shape[0]
    x = data.reshape(n_neurons, -1)
    x_condition = (data - data.mean(axis=1, keepdims=True)).reshape(n_neurons, -1)
    gram = x @ x.T
    cross = x_condition @ x.T
    eigvals, eigvecs = np.linalg.eigh(gram)
    kept = eigvals > 1e-10 * eigvals[-1]
    regression = cross @ (eigvecs[:, kept] / eigvals[kept]) @ eigvecs[:, kept].T
    fitted_vals, fitted_vecs = np.linalg.eigh(regression @ cross.T)
    order = np.argsort(fitted_vals)[::-1][:n_components]
    encoder = _canonical_sign(fitted_vecs[:, order])
    decoder = encoder.T @ regression
    projected = (decoder @ x).reshape(-1, *data.shape[1:])
    captured = 2.0 * np.sum((decoder @ gram) * encoder.T, axis=1)
    captured -= np.sum((decoder @ gram) * decoder, axis=1)
    total = np.trace(gram)
    return projected, captured / total if total > 0 else captured


def _fa_from_matrix(mat: np.ndarray[Any, Any], n_factors: int, n_iter: int) -> _DimResult:
    """Factor analysis EM of a centred ``(n_neurons, n_bins)`` matrix.

    The loadings start from the leading eigenvectors of the sample covariance, scaled by
    the square root of their eigenvalues and with fixed sign.
    """
    _d, t = mat.shape
    cov = mat @ mat.T / t
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1][:n_factors]
    loadings = _canonical_sign(eigvecs[:, order] * np.sqrt(np.clip(eigvals[order], 0.0, None)))
    nf = loadings.shape[1]
    eye_nf = np.eye(nf)
    psi = np.diag(cov).copy()
    for _ in range(n_iter):
        psi_inv = 1.0 / (psi + 1e-10)
        m = loadings.T @ (psi_inv[:, None] * loadings) + eye_nf
        cf = cho_factor(m, lower=True)
        m_inv = cho_solve(cf, eye_nf)
        beta = cho_solve(cf, (loadings * psi_inv[:, None]).T)
        ez = beta @ mat
        ezzt = m_inv + ez @ ez.T / t
        mat_ez_t = mat @ ez.T / t
        cf2 = cho_factor(ezzt, lower=True)
        loadings = cho_solve(cf2, mat_ez_t.T).T
        psi = np.clip(np.diag(cov - loadings @ ez @ mat.T / t), 1e-6, None)
    return loadings, psi


# ── backend loaders ───────────────────────────────────────────────────


def _load_rust_dim(name: str) -> Any | None:
    """Return a Rust dimensionality entry point, or ``None`` when absent."""
    try:
        return getattr(_importlib.import_module("sc_neurocore_engine"), name)
    except (ImportError, AttributeError):
        return None


_rust_pca: Any | None = _load_rust_dim("py_pca_components")
_rust_demixed: Any | None = _load_rust_dim("py_demixed_components")
_rust_fa: Any | None = _load_rust_dim("py_factor_loadings")

_julia_dim: Any | None = None
_go_dim_lib: Any | None = None
_mojo_dim_lib: Any | None = None


def _ensure_julia_dim() -> bool:
    """Lazy-load the Julia dimensionality module, ``True`` when available."""
    from sc_neurocore.accel.julia.kernel import JuliaKernel

    global _julia_dim
    if _julia_dim is None:
        source = _Path(_accel_path("julia", "analysis", "dimensionality.jl"))
        try:
            _julia_dim = JuliaKernel(source, "DimensionalityAccel").require()
        except (ImportError, FileNotFoundError):
            return False
    return True


_GO_SIG = [
    _ctypes.POINTER(_ctypes.c_double),
    _ctypes.c_int,
    _ctypes.c_int,
    _ctypes.c_int,
    _ctypes.POINTER(_ctypes.c_double),
    _ctypes.POINTER(_ctypes.c_double),
]


def _ensure_go_dim() -> bool:
    """Lazy-load the Go dimensionality c-shared library, ``True`` when available."""
    global _go_dim_lib
    if _go_dim_lib is not None:
        return True
    so_path = _accel_path("go", "dimensionality", "libdimensionality.so")
    if not _os.path.isfile(so_path):
        return False
    try:
        lib: Any = _ctypes.CDLL(so_path)
    except OSError:
        return False
    names = ("pca_from_matrix_c", "demixed_from_array_c", "factor_analysis_c")
    if any(getattr(lib, n, None) is None for n in names):
        return False
    lib.pca_from_matrix_c.argtypes = _GO_SIG
    lib.pca_from_matrix_c.restype = _ctypes.c_int
    lib.demixed_from_array_c.argtypes = [_GO_SIG[0], _ctypes.c_int, *_GO_SIG[1:]]
    lib.demixed_from_array_c.restype = _ctypes.c_int
    lib.factor_analysis_c.argtypes = _GO_SIG + [_ctypes.c_int]
    lib.factor_analysis_c.restype = _ctypes.c_int
    _go_dim_lib = lib
    return True


def _ensure_mojo_dim() -> bool:
    """Lazy-load the Mojo dimensionality shared library, ``True`` when available."""
    from sc_neurocore.accel.mojo.native_library import load_mojo_library

    global _mojo_dim_lib
    if _mojo_dim_lib is not None:
        return True
    so_path = _accel_path("mojo", "kernels", "libdimensionality.so")
    if not _os.path.isfile(so_path):
        return False
    try:
        lib: Any = load_mojo_library(so_path)
    except OSError:
        return False
    names = ("pca_from_matrix_c", "demixed_from_array_c", "factor_analysis_c")
    if any(getattr(lib, n, None) is None for n in names):
        return False
    lib.pca_from_matrix_c.argtypes = [_ctypes.c_int64] * 6
    lib.pca_from_matrix_c.restype = _ctypes.c_int64
    lib.demixed_from_array_c.argtypes = [_ctypes.c_int64] * 7
    lib.demixed_from_array_c.restype = _ctypes.c_int64
    lib.factor_analysis_c.argtypes = [_ctypes.c_int64] * 7
    lib.factor_analysis_c.restype = _ctypes.c_int64
    _mojo_dim_lib = lib
    return True


# ── dispatch ───────────────────────────────────────────────────────────

_DIM_BACKENDS = ("auto", "python", "rust", "julia", "go", "mojo")


def _check_backend(backend: str) -> None:
    if backend not in _DIM_BACKENDS:
        raise ValueError(f"dimensionality backend {backend!r} is not available")


def _pca_dispatch(mat: np.ndarray[Any, Any], n_components: int, backend: str) -> _DimResult:
    _check_backend(backend)
    d, t = mat.shape
    nc = min(n_components, d)
    if backend == "rust":
        if _rust_pca is None:
            raise RuntimeError("Rust dimensionality backend is not available in this environment")
        proj, expl = _rust_pca(mat, n_components)
        return np.asarray(proj).reshape(nc, t), np.asarray(expl)
    if backend == "julia":
        if not _ensure_julia_dim():
            raise RuntimeError("Julia dimensionality backend is not available")
        mod: Any = _julia_dim
        proj, expl = mod.pca_from_matrix(mat, n_components)
        return np.asarray(proj), np.asarray(expl)
    if backend == "go":
        if not _ensure_go_dim():
            raise RuntimeError("Go dimensionality backend is not available")
        lib: Any = _go_dim_lib
        buf = np.ascontiguousarray(mat, dtype=np.float64).reshape(-1)
        proj = np.zeros(nc * t, dtype=np.float64)
        expl = np.zeros(nc, dtype=np.float64)
        check_batch_status(
            "pca_from_matrix_c",
            lib.pca_from_matrix_c(
                buf.ctypes.data_as(_ctypes.POINTER(_ctypes.c_double)),
                d,
                t,
                nc,
                proj.ctypes.data_as(_ctypes.POINTER(_ctypes.c_double)),
                expl.ctypes.data_as(_ctypes.POINTER(_ctypes.c_double)),
            ),
        )
        return proj.reshape(nc, t), expl
    if backend == "mojo":
        if not _ensure_mojo_dim():
            raise RuntimeError("Mojo dimensionality backend is not available")
        lib2: Any = _mojo_dim_lib
        buf = np.ascontiguousarray(mat, dtype=np.float64).reshape(-1)
        proj = np.zeros(nc * t, dtype=np.float64)
        expl = np.zeros(nc, dtype=np.float64)
        check_batch_status(
            "pca_from_matrix_c",
            lib2.pca_from_matrix_c(buf.ctypes.data, d, t, nc, proj.ctypes.data, expl.ctypes.data),
        )
        return proj.reshape(nc, t), expl
    return _pca_from_matrix(mat, n_components)


def _demixed_dispatch(data: np.ndarray[Any, Any], n_components: int, backend: str) -> _DimResult:
    _check_backend(backend)
    d, n_cond, t = data.shape
    nc = min(n_components, d)
    if backend == "rust":
        if _rust_demixed is None:
            raise RuntimeError("Rust dimensionality backend is not available in this environment")
        proj, expl = _rust_demixed(data, n_components)
        return np.asarray(proj).reshape(nc, n_cond, t), np.asarray(expl)
    if backend == "julia":
        if not _ensure_julia_dim():
            raise RuntimeError("Julia dimensionality backend is not available")
        mod: Any = _julia_dim
        proj, expl = mod.demixed_from_array(data, n_components)
        return np.asarray(proj), np.asarray(expl)
    if backend == "go":
        if not _ensure_go_dim():
            raise RuntimeError("Go dimensionality backend is not available")
        lib: Any = _go_dim_lib
        proj = np.zeros((nc, n_cond, t), dtype=np.float64)
        expl = np.zeros(nc, dtype=np.float64)
        check_batch_status(
            "demixed_from_array_c",
            lib.demixed_from_array_c(
                data.ctypes.data_as(_ctypes.POINTER(_ctypes.c_double)),
                d,
                n_cond,
                t,
                nc,
                proj.ctypes.data_as(_ctypes.POINTER(_ctypes.c_double)),
                expl.ctypes.data_as(_ctypes.POINTER(_ctypes.c_double)),
            ),
        )
        return proj, expl
    if backend == "mojo":
        if not _ensure_mojo_dim():
            raise RuntimeError("Mojo dimensionality backend is not available")
        lib2: Any = _mojo_dim_lib
        proj = np.zeros((nc, n_cond, t), dtype=np.float64)
        expl = np.zeros(nc, dtype=np.float64)
        check_batch_status(
            "demixed_from_array_c",
            lib2.demixed_from_array_c(
                data.ctypes.data, d, n_cond, t, nc, proj.ctypes.data, expl.ctypes.data
            ),
        )
        return proj, expl
    return _demixed_from_array(data, n_components)


def _fa_dispatch(
    mat: np.ndarray[Any, Any], n_factors: int, n_iter: int, backend: str
) -> _DimResult:
    _check_backend(backend)
    d, _t = mat.shape
    nf = min(n_factors, d)
    if backend == "rust":
        if _rust_fa is None:
            raise RuntimeError("Rust dimensionality backend is not available in this environment")
        loadings, psi = _rust_fa(mat, n_factors, n_iter)
        return np.asarray(loadings).reshape(d, nf), np.asarray(psi)
    if backend == "julia":
        if not _ensure_julia_dim():
            raise RuntimeError("Julia dimensionality backend is not available")
        mod: Any = _julia_dim
        loadings, psi = mod.factor_analysis(mat, n_factors, n_iter)
        return np.asarray(loadings), np.asarray(psi)
    if backend == "go":
        if not _ensure_go_dim():
            raise RuntimeError("Go dimensionality backend is not available")
        lib: Any = _go_dim_lib
        buf = np.ascontiguousarray(mat, dtype=np.float64).reshape(-1)
        loadings = np.zeros(d * nf, dtype=np.float64)
        psi = np.zeros(d, dtype=np.float64)
        check_batch_status(
            "factor_analysis_c",
            lib.factor_analysis_c(
                buf.ctypes.data_as(_ctypes.POINTER(_ctypes.c_double)),
                d,
                _t,
                nf,
                loadings.ctypes.data_as(_ctypes.POINTER(_ctypes.c_double)),
                psi.ctypes.data_as(_ctypes.POINTER(_ctypes.c_double)),
                n_iter,
            ),
        )
        return loadings.reshape(d, nf), psi
    if backend == "mojo":
        if not _ensure_mojo_dim():
            raise RuntimeError("Mojo dimensionality backend is not available")
        lib2: Any = _mojo_dim_lib
        buf = np.ascontiguousarray(mat, dtype=np.float64).reshape(-1)
        loadings = np.zeros(d * nf, dtype=np.float64)
        psi = np.zeros(d, dtype=np.float64)
        check_batch_status(
            "factor_analysis_c",
            lib2.factor_analysis_c(
                buf.ctypes.data, d, _t, nf, loadings.ctypes.data, psi.ctypes.data, n_iter
            ),
        )
        return loadings.reshape(d, nf), psi
    return _fa_from_matrix(mat, n_factors, n_iter)


# ── public API ─────────────────────────────────────────────────────────


def spike_train_pca(
    trains: list[np.ndarray[Any, Any]],
    n_components: int = 3,
    bin_size: int = 10,
    backend: str = "auto",
) -> _DimResult:
    """Principal components of the binned spike counts of a population.

    The components are the leading eigenvectors of the covariance matrix between the
    neurons.

    Parameters
    ----------
    trains : list[np.ndarray[Any, Any]]
        One spike train per neuron.
    n_components : int, default=3
        Number of components to keep, at most one per neuron.
    bin_size : int, default=10
        Number of time steps per bin.
    backend : str, default="auto"
        ``"python"``, ``"rust"``, ``"julia"``, ``"go"`` or ``"mojo"``; ``"auto"`` takes the
        NumPy code of ``"python"``.

    Returns
    -------
    _DimResult
        The centred counts projected on the components, shape ``(n_components, n_bins)``,
        and the share of the total variance in every component. Both are empty without
        trains. A single neuron is returned as its own component.
    """
    _check_backend(backend)
    if not trains:
        return np.array([[]]), np.array([])
    mat, d, _t = _pca_matrix(trains, bin_size)
    if d < 2:
        return mat[:1], np.array([1.0])
    return _pca_dispatch(mat, n_components, backend)


def demixed_pca(
    trains_by_condition: dict[int, list[np.ndarray[Any, Any]]],
    n_components: int = 3,
    bin_size: int = 10,
    backend: str = "auto",
) -> _DimResult:
    """Find directions between neurons that carry the differences between conditions.

    This is the demixed principal component analysis of Kobak et al. (2016),
    doi:10.7554/eLife.10989, for one kind of condition. The counts of all neurons form a
    matrix ``X`` with one row per neuron and one column per condition and bin, centred for
    every neuron. ``X_t`` is its mean over the conditions and ``X_c = X - X_t`` the part that
    depends on the condition. The method minimises ``|X_c - F D X|^2`` over encoders ``F`` with
    ``n_components`` orthonormal columns and decoders ``D``: ``A = X_c X^+`` is the regression,
    ``F`` holds the leading left singular vectors of ``A X`` and ``D = F' A``. The projections
    ``D X`` follow the condition with as little as possible of the time course that all
    conditions share. ``X_t`` has components of its own, which are not computed.

    The fit has no regularisation (``lambda = 0`` in the paper). With few bins and many
    neurons it follows the noise of single trials, so give it spike counts summed or averaged
    over trials.

    Parameters
    ----------
    trains_by_condition : dict[int, list[np.ndarray[Any, Any]]]
        For every condition the trains of the same neurons in the same order. Conditions
        without trains are left out; other numbers of trains are refused with a ``ValueError``.
    n_components : int, default=3
        Number of components to keep, at most one per neuron.
    bin_size : int, default=10
        Number of time steps per bin.
    backend : str, default="auto"
        See :func:`spike_train_pca`.

    Returns
    -------
    _DimResult
        The projections ``D X``, shape ``(n_components, n_conditions, n_bins)``, conditions in
        ascending order, and for every component the explained variance
        ``(|X|^2 - |X - f d X|^2) / |X|^2``, where ``f`` is its column of ``F`` and ``d`` its row
        of ``D``. Both are empty with fewer than two conditions.
    """
    _check_backend(backend)
    data = _demixed_array(trains_by_condition, bin_size)
    if data is None:
        return np.empty((0, 0, 0)), np.array([])
    return _demixed_dispatch(data, n_components, backend)


def factor_analysis(
    trains: list[np.ndarray[Any, Any]],
    n_factors: int = 3,
    bin_size: int = 10,
    n_iter: int = 50,
    backend: str = "auto",
) -> _DimResult:
    """Fit the factor analysis model to the binned spike counts of a population.

    The centred counts of a bin are ``x = L z + u`` with independent standard normal factors
    ``z`` and independent noise ``u`` of variance ``psi_i`` for neuron ``i``. Expectation
    maximisation (Rubin and Thayer 1982, doi:10.1007/BF02293851) raises the likelihood of
    ``L`` and ``psi`` in every iteration, with the steps of Ghahramani and Hinton (1996),
    technical report CRG-TR-96-1, equations 4 to 6. The posterior covariance
    ``(I + L' Psi^-1 L)^-1`` is the same in all bins and enters ``E[z z']`` once.

    Parameters
    ----------
    trains : list[np.ndarray[Any, Any]]
        One spike train per neuron.
    n_factors : int, default=3
        Number of factors, at most one per neuron.
    bin_size : int, default=10
        Number of time steps per bin.
    n_iter : int, default=50
        Number of iterations, all of which are run.
    backend : str, default="auto"
        See :func:`spike_train_pca`.

    Returns
    -------
    _DimResult
        The loadings ``L``, shape ``(n_neurons, n_factors)``, which are unique up to a
        rotation of the factors, and the variances ``psi``, shape ``(n_neurons,)``, kept at
        1e-6 or above. Both are empty without trains.
    """
    _check_backend(backend)
    if not trains:
        return np.array([]), np.array([])
    mat, _d, _t = _pca_matrix(trains, bin_size)
    return _fa_dispatch(mat, n_factors, n_iter, backend)
