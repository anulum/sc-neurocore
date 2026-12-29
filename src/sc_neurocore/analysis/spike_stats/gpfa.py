# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — GPFA -- Gaussian Process Factor Analysis

"""GPFA -- Gaussian Process Factor Analysis.

Yu, Cunningham, Santhanam, Ryu, Shenoy, Sahani (2009)
"Gaussian-process factor analysis for low-dimensional single-trial
analysis of neural population activity." J. Neurophysiol. 102:614-635.

Extracts smooth low-dimensional latent trajectories from binned spike
counts via EM with squared-exponential GP priors on latent dimensions.
The EM learns the loadings, the offsets and the noise. Yu et al. also learn
the timescales of the priors; here they stay at two bins.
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
from sc_neurocore.utils.steps import steps_within

from .basic import bin_spike_train

# Trajectories, C, d, R and the log-likelihood after every iteration.
_EmResult = tuple[
    np.ndarray[Any, Any],
    np.ndarray[Any, Any],
    np.ndarray[Any, Any],
    np.ndarray[Any, Any],
    list[float],
]


def _accel_path(*parts: str) -> str:
    """Absolute path to a backend asset under the ``accel`` tree."""
    root = _os.path.dirname(_os.path.dirname(_os.path.dirname(__file__)))
    return _os.path.join(root, "accel", *parts)


def _as_double_ptr(arr: np.ndarray[Any, Any]) -> Any:
    """Return a ``ctypes`` double pointer to a contiguous float64 array."""
    return arr.ctypes.data_as(_ctypes.POINTER(_ctypes.c_double))


def _load_rust_gpfa_em() -> Any | None:
    """Return the Rust GPFA EM entry point, or ``None`` when the engine is absent."""
    try:
        return _importlib.import_module("sc_neurocore_engine").py_gpfa_em
    except (ImportError, AttributeError):
        return None


# Rust acceleration backend — probed at import (the wheel import is cheap).
_rust_gpfa_em: Any | None = _load_rust_gpfa_em()

# Julia / Go / Mojo backends — loaded lazily on first explicit request.
_julia_gpfa: Any | None = None
_go_gpfa_lib: Any | None = None
_mojo_gpfa_lib: Any | None = None


def _ensure_julia_gpfa() -> bool:
    """Lazy-load the Julia GPFA module, returning ``True`` when available."""
    from sc_neurocore.accel.julia.kernel import JuliaKernel

    global _julia_gpfa
    if _julia_gpfa is None:
        source = _Path(_accel_path("julia", "analysis", "gpfa.jl"))
        try:
            _julia_gpfa = JuliaKernel(source, "GpfaAccel").require()
        except (ImportError, FileNotFoundError):
            return False
    return True


def _ensure_go_gpfa() -> bool:
    """Lazy-load the Go GPFA c-shared library, returning ``True`` when available."""
    global _go_gpfa_lib
    if _go_gpfa_lib is not None:
        return True
    so_path = _accel_path("go", "gpfa", "libgpfa.so")
    if not _os.path.isfile(so_path):
        return False
    try:
        lib = _ctypes.CDLL(so_path)
    except OSError:
        return False
    fn = getattr(lib, "gpfa_em_c", None)
    if fn is None:
        return False
    dp = _ctypes.POINTER(_ctypes.c_double)
    fn.argtypes = [dp] * 5 + [_ctypes.c_int] * 4 + [_ctypes.c_double] + [dp] * 3
    fn.restype = _ctypes.c_int
    _go_gpfa_lib = lib
    return True


def _ensure_mojo_gpfa() -> bool:
    """Lazy-load the Mojo GPFA shared library, returning ``True`` when available.

    Built once via::

        cd src/sc_neurocore/accel/mojo/kernels
        mojo build --emit shared-lib -o libgpfa.so gpfa.mojo

    Per ``feedback_mojo_026_ffi_pattern``, the ``@export`` signature accepts no
    parametric pointer types, so every array is passed as a raw ``int64`` address
    (``numpy.ndarray.ctypes.data``) and the lone ``tol`` scalar as a ``c_double``.
    """
    from sc_neurocore.accel.mojo.native_library import load_mojo_library

    global _mojo_gpfa_lib
    if _mojo_gpfa_lib is not None:
        return True
    so_path = _accel_path("mojo", "kernels", "libgpfa.so")
    if not _os.path.isfile(so_path):
        return False
    try:
        lib = load_mojo_library(so_path)
    except OSError:
        return False
    fn = getattr(lib, "gpfa_em_c", None)
    if fn is None:
        return False
    # 13 args: 5 input addresses + 4 size scalars + tol + 3 output addresses.
    fn.argtypes = (
        [_ctypes.c_int64] * 5 + [_ctypes.c_int64] * 4 + [_ctypes.c_double] + [_ctypes.c_int64] * 3
    )
    fn.restype = _ctypes.c_int64
    _mojo_gpfa_lib = lib
    return True


def _gp_kernel(n_bins: int, tau: float, sigma: float = 1.0) -> np.ndarray[Any, Any]:
    """Squared-exponential kernel matrix for *n_bins* time points, ``tau`` counted in bins."""
    t = np.arange(n_bins, dtype=np.float64)
    diff = t[:, None] - t[None, :]
    return sigma**2 * np.exp(-0.5 * diff**2 / (tau**2 + 1e-12))


def _gpfa_precision(
    C: np.ndarray[Any, Any],
    R_diag: np.ndarray[Any, Any],
    K_all: list[np.ndarray[Any, Any]],
    n_bins: int,
) -> tuple[np.ndarray[Any, Any], float]:
    """Assemble the posterior precision and the GP prior log-determinant.

    Returns ``(M, log|K|)`` where ``M = blkdiag(K_j^{-1}) + AᵀR⁻¹A`` is the
    symmetric positive-definite ``n_state × n_state`` precision (``n_state =
    n_latents · n_bins``) and ``log|K|`` is the log-determinant of the block-diagonal
    GP prior. Each GP kernel is factored once via Cholesky and reused for both the
    block inverse and its log-determinant, so the likelihood need not refactor them.
    ``AᵀR⁻¹A`` has the Kronecker form ``δ_{s,t} (CᵀR⁻¹C)[j,k]``, adding the constant
    ``(CᵀR⁻¹C)[j,k]`` along the time-diagonal of each ``(j, k)`` block. Each kernel
    carries a ``1e-6`` jitter so the regularised kernel is the model kernel
    everywhere (E-step and likelihood stay mutually consistent).
    """
    n_latents = C.shape[1]
    n_state = n_latents * n_bins
    r_inv = 1.0 / R_diag
    ctr_inv_c = C.T @ (r_inv[:, None] * C)  # (n_latents, n_latents)
    eye_b = np.eye(n_bins)
    m = np.zeros((n_state, n_state))
    logdet_k = 0.0
    for j in range(n_latents):
        chol = cho_factor(K_all[j] + 1e-6 * eye_b, lower=True, check_finite=False)
        logdet_k += 2.0 * float(np.sum(np.log(np.abs(np.diag(chol[0])))))
        sl = slice(j * n_bins, (j + 1) * n_bins)
        m[sl, sl] = cho_solve(chol, eye_b, check_finite=False)
    idx = np.arange(n_bins)
    for j in range(n_latents):
        for k in range(n_latents):
            m[j * n_bins + idx, k * n_bins + idx] += ctr_inv_c[j, k]
    return m, logdet_k


def _gpfa_e_step(
    Y: np.ndarray[Any, Any],
    C: np.ndarray[Any, Any],
    d: np.ndarray[Any, Any],
    R: np.ndarray[Any, Any],
    K_all: list[np.ndarray[Any, Any]],
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Joint Gaussian posterior ``p(x|y)`` over all latents and time points.

    The posterior precision ``M`` (see :func:`_gpfa_precision`) is Cholesky-factored
    once via LAPACK; the same factor yields the posterior mean (``M⁻¹`` applied to
    ``AᵀR⁻¹ y``) and the posterior covariance (``M⁻¹``). Working on the
    ``n_state``-dimensional state rather than the ``n_obs``-dimensional observation
    avoids the dense ``(n_neurons·n_bins)²`` solve of the naive form.
    """
    n_bins = Y.shape[1]
    n_latents = C.shape[1]
    r_diag = np.diag(R)

    m, _ = _gpfa_precision(C, r_diag, K_all, n_bins)
    factor = cho_factor(m, lower=True, check_finite=False)

    y_centered = Y - d[:, None]
    rhs = (C.T @ ((1.0 / r_diag)[:, None] * y_centered)).reshape(n_latents * n_bins)
    x_post = cho_solve(factor, rhs, check_finite=False).reshape(n_latents, n_bins)
    sigma_post = cho_solve(factor, np.eye(n_latents * n_bins), check_finite=False)

    xx_post = x_post @ x_post.T
    for t_idx in range(n_bins):
        block = sigma_post[t_idx::n_bins, t_idx::n_bins]
        xx_post = xx_post + block
    return x_post, xx_post


def _gpfa_m_step(
    Y: np.ndarray[Any, Any], x_post: np.ndarray[Any, Any], xx_post: np.ndarray[Any, Any]
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Update C, d, R from sufficient statistics.

    C and d solve one regression of the counts on the latents and a constant. Its normal
    equations separate into ``C = S_yx S_xx^{-1}`` and ``d = mean(y) - C mean(x)``, where the
    sums of products ``S`` are taken around the means.
    """
    n_neurons, n_bins = Y.shape

    y_mean, x_mean = Y.mean(axis=1), x_post.mean(axis=1)
    Y_centered = Y - y_mean[:, None]

    # The centred second moment of the latents holds their posterior covariance, so it is
    # symmetric positive-definite and the solve goes through Cholesky.
    Yx = Y_centered @ x_post.T  # (n_neurons, n_latents)
    s_xx = xx_post - n_bins * np.outer(x_mean, x_mean)
    factor = cho_factor(s_xx + 1e-8 * np.eye(s_xx.shape[0]), lower=True, check_finite=False)
    C_new = cho_solve(factor, Yx.T, check_finite=False).T
    d_new = y_mean - C_new @ x_mean

    # R_new = diag(S_yy - C S_xy) / T
    YYt = Y_centered @ Y_centered.T / n_bins
    CxYt = C_new @ x_post @ Y_centered.T / n_bins
    R_diag = np.diag(YYt - CxYt)
    R_diag = np.clip(R_diag, 1e-6, None)
    R_new = np.diag(R_diag)

    return C_new, d_new, R_new


def _gpfa_log_likelihood(
    Y: np.ndarray[Any, Any],
    C: np.ndarray[Any, Any],
    d: np.ndarray[Any, Any],
    R: np.ndarray[Any, Any],
    K_all: list[np.ndarray[Any, Any]],
) -> np.float64:
    r"""Exact marginal Gaussian log likelihood via the Woodbury identity.

    The marginal covariance is :math:`\Sigma = A K A^\top + (I_T \otimes R)` with
    :math:`A` the block design matrix, :math:`K` the block-diagonal GP prior and
    :math:`R` diagonal. Forming :math:`\Sigma` densely is :math:`O(n_\text{obs}^3)`;
    instead the Woodbury identity and the matrix-determinant lemma express both the
    quadratic form and the log-determinant through the ``n_state × n_state``
    posterior precision :math:`M = K^{-1} + A^\top R^{-1} A` (Cholesky-factored):

    .. math::
        y^\top \Sigma^{-1} y &= y^\top R^{-1} y - (A^\top R^{-1} y)^\top M^{-1}
            (A^\top R^{-1} y) \\
        \log|\Sigma| &= \log|M| + \log|K| + \log|R_\text{big}|

    This is the structured estimator of Yu et al. (2009); it is the exact marginal
    likelihood of the regularised model (each GP kernel carries the same ``1e-6``
    jitter as the E-step), not an approximation.
    """
    n_neurons, n_bins = Y.shape
    n_latents = C.shape[1]
    n_obs = n_neurons * n_bins

    r_diag = np.diag(R)
    if np.any(r_diag <= 0.0):
        raise np.linalg.LinAlgError("GPFA observation noise must be positive definite")
    r_inv = 1.0 / r_diag

    # M is positive-definite whenever the noise is (guarded above), so the Cholesky
    # cannot fail here; any failure surfaces as a LinAlgError to the caller.
    m, logdet_k = _gpfa_precision(C, r_diag, K_all, n_bins)
    chol_m = np.linalg.cholesky(m)
    logdet_m = 2.0 * float(np.sum(np.log(np.diag(chol_m))))

    y_centered = Y - d[:, None]
    rhs = (C.T @ (r_inv[:, None] * y_centered)).reshape(n_latents * n_bins)
    x_mean = cho_solve((chol_m, True), rhs, check_finite=False)
    quad = float(np.sum(r_inv[:, None] * y_centered * y_centered)) - float(rhs @ x_mean)

    logdet_r_big = float(n_bins * np.sum(np.log(r_diag)))
    logdet_sigma = logdet_m + logdet_k + logdet_r_big
    evidence: np.float64 = np.float64(-0.5 * (quad + logdet_sigma + n_obs * np.log(2.0 * np.pi)))
    return evidence


def gpfa_pca_init(
    Y: np.ndarray[Any, Any], n_latents: int, bin_ms: float
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Compute start values of the GPFA parameters from a principal component analysis.

    The loading matrix ``C`` holds the first ``n_latents`` left singular vectors of the
    centred data, scaled by their singular values. The entry of largest magnitude in each
    column is positive, so the result does not depend on the linear algebra library. Yu et
    al. (2009) start from a factor analysis.

    Parameters
    ----------
    Y : np.ndarray[Any, Any]
        Binned spike counts, shape ``(n_neurons, n_bins)``.
    n_latents : int
        Number of latent dimensions.
    bin_ms : float
        Width of a bin (ms).

    Returns
    -------
    tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any]]
        ``(C, d, R, tau)``: loadings ``(n_neurons, n_latents)``, offsets ``(n_neurons,)``,
        covariance of the noise ``(n_neurons, n_neurons)`` and timescales ``(n_latents,)`` in
        ms, two bins each. :func:`gpfa_em` counts timescales in bins and takes
        ``tau / bin_ms``.
    """
    n_neurons, n_bins = Y.shape
    d = Y.mean(axis=1)
    y_centered = Y - d[:, None]
    u, s, _ = np.linalg.svd(y_centered, full_matrices=False)
    u = u[:, :n_latents]
    s = s[:n_latents]
    max_abs_row = np.argmax(np.abs(u), axis=0)
    signs = np.sign(u[max_abs_row, np.arange(u.shape[1])])
    signs[signs == 0] = 1.0
    c = u * signs * (s / np.sqrt(max(n_bins, 1)))
    r = np.diag(Y.var(axis=1) + 1e-4)
    tau = np.full(n_latents, bin_ms * 2.0)
    return c, d, r, tau


def gpfa_em(
    Y: np.ndarray[Any, Any],
    C0: np.ndarray[Any, Any],
    d0: np.ndarray[Any, Any],
    R0: np.ndarray[Any, Any],
    tau: np.ndarray[Any, Any],
    max_iter: int,
    tol: float,
) -> _EmResult:
    """Run the EM iterations of GPFA from given start values.

    Every iteration infers the latents from the counts (E step) and then fits ``C``, ``d``
    and ``R`` to them (M step). The timescales stay as they are given.

    Parameters
    ----------
    Y : np.ndarray[Any, Any]
        Binned spike counts, shape ``(n_neurons, n_bins)``.
    C0 : np.ndarray[Any, Any]
        First loadings, shape ``(n_neurons, n_latents)``.
    d0 : np.ndarray[Any, Any]
        First offsets, shape ``(n_neurons,)``.
    R0 : np.ndarray[Any, Any]
        First covariance of the noise, diagonal, shape ``(n_neurons, n_neurons)``.
    tau : np.ndarray[Any, Any]
        Timescales counted in bins, shape ``(n_latents,)``.
    max_iter : int
        Largest number of iterations.
    tol : float
        The iterations end when the log-likelihood changes by less than this.

    Returns
    -------
    _EmResult
        ``(trajectories, C, d, R, log_likelihoods)``. The trajectories, shape
        ``(n_latents, n_bins)``, come from the last E step and so from the parameters before
        the last M step. The log-likelihoods are those of the parameters after each M step.
    """
    n_latents = int(C0.shape[1])
    n_bins = int(Y.shape[1])
    k_all = [_gp_kernel(n_bins, float(tau[j])) for j in range(n_latents)]

    C = C0.astype(np.float64, copy=True)
    d = d0.astype(np.float64, copy=True)
    R = R0.astype(np.float64, copy=True)

    log_liks: list[float] = []
    x_post = np.zeros((n_latents, n_bins), dtype=np.float64)
    for _ in range(max_iter):
        x_post, xx_post = _gpfa_e_step(Y, C, d, R, k_all)
        C, d, R = _gpfa_m_step(Y, x_post, xx_post)
        log_liks.append(float(_gpfa_log_likelihood(Y, C, d, R, k_all)))
        if len(log_liks) > 1 and abs(log_liks[-1] - log_liks[-2]) < tol:
            break

    return x_post, C, d, R, log_liks


def _run_rust_gpfa_em(
    Y: np.ndarray[Any, Any],
    C0: np.ndarray[Any, Any],
    d0: np.ndarray[Any, Any],
    R0: np.ndarray[Any, Any],
    tau: np.ndarray[Any, Any],
    max_iter: int,
    tol: float,
) -> _EmResult:
    """Dispatch the EM loop to the Rust engine and rebuild NumPy outputs."""
    assert _rust_gpfa_em is not None
    n_neurons, n_bins = Y.shape
    n_latents = int(C0.shape[1])
    x_flat, c_flat, d_out, r_diag, log_liks = _rust_gpfa_em(
        np.ascontiguousarray(Y, dtype=np.float64).reshape(-1),
        n_neurons,
        n_bins,
        np.ascontiguousarray(C0, dtype=np.float64).reshape(-1),
        np.ascontiguousarray(d0, dtype=np.float64),
        np.ascontiguousarray(np.diag(R0), dtype=np.float64),
        np.ascontiguousarray(tau, dtype=np.float64),
        n_latents,
        int(max_iter),
        float(tol),
    )
    return (
        np.asarray(x_flat, dtype=np.float64).reshape(n_latents, n_bins),
        np.asarray(c_flat, dtype=np.float64).reshape(n_neurons, n_latents),
        np.asarray(d_out, dtype=np.float64),
        np.diag(np.asarray(r_diag, dtype=np.float64)),
        [float(v) for v in log_liks],
    )


def _run_julia_gpfa_em(
    Y: np.ndarray[Any, Any],
    C0: np.ndarray[Any, Any],
    d0: np.ndarray[Any, Any],
    R0: np.ndarray[Any, Any],
    tau: np.ndarray[Any, Any],
    max_iter: int,
    tol: float,
) -> _EmResult:
    """Dispatch the EM loop to the Julia backend and rebuild NumPy outputs."""
    assert _julia_gpfa is not None
    result = _julia_gpfa.gpfa_em(
        np.ascontiguousarray(Y, dtype=np.float64),
        np.ascontiguousarray(C0, dtype=np.float64),
        np.ascontiguousarray(d0, dtype=np.float64),
        np.ascontiguousarray(np.diag(R0), dtype=np.float64),
        np.ascontiguousarray(tau, dtype=np.float64),
        int(max_iter),
        float(tol),
    )
    return (
        np.asarray(result.trajectories, dtype=np.float64),
        np.asarray(result.C, dtype=np.float64),
        np.asarray(result.d, dtype=np.float64),
        np.diag(np.asarray(result.R_diag, dtype=np.float64)),
        [float(v) for v in result.log_liks],
    )


def _run_go_gpfa_em(
    Y: np.ndarray[Any, Any],
    C0: np.ndarray[Any, Any],
    d0: np.ndarray[Any, Any],
    R0: np.ndarray[Any, Any],
    tau: np.ndarray[Any, Any],
    max_iter: int,
    tol: float,
) -> _EmResult:
    """Dispatch the EM loop to the Go c-shared backend and rebuild NumPy outputs."""
    assert _go_gpfa_lib is not None
    n_neurons, n_bins = Y.shape
    n_latents = int(C0.shape[1])
    y_buf = np.ascontiguousarray(Y, dtype=np.float64).reshape(-1)
    c0_buf = np.ascontiguousarray(C0, dtype=np.float64).reshape(-1)
    d0_buf = np.ascontiguousarray(d0, dtype=np.float64)
    r0_buf = np.ascontiguousarray(np.diag(R0), dtype=np.float64)
    tau_buf = np.ascontiguousarray(tau, dtype=np.float64)
    x_out = np.zeros(n_latents * n_bins, dtype=np.float64)
    params_out = np.zeros(n_neurons * n_latents + 2 * n_neurons, dtype=np.float64)
    loglik_out = np.zeros(max_iter + 1, dtype=np.float64)
    check_batch_status(
        "gpfa_em_c",
        _go_gpfa_lib.gpfa_em_c(
            _as_double_ptr(y_buf),
            _as_double_ptr(c0_buf),
            _as_double_ptr(d0_buf),
            _as_double_ptr(r0_buf),
            _as_double_ptr(tau_buf),
            n_neurons,
            n_bins,
            n_latents,
            int(max_iter),
            _ctypes.c_double(float(tol)),
            _as_double_ptr(x_out),
            _as_double_ptr(params_out),
            _as_double_ptr(loglik_out),
        ),
    )
    c_end = n_neurons * n_latents
    n_iter = int(loglik_out[0])
    return (
        x_out.reshape(n_latents, n_bins),
        params_out[:c_end].reshape(n_neurons, n_latents).copy(),
        params_out[c_end : c_end + n_neurons].copy(),
        np.diag(params_out[c_end + n_neurons : c_end + 2 * n_neurons].copy()),
        [float(v) for v in loglik_out[1 : 1 + n_iter]],
    )


def _run_mojo_gpfa_em(
    Y: np.ndarray[Any, Any],
    C0: np.ndarray[Any, Any],
    d0: np.ndarray[Any, Any],
    R0: np.ndarray[Any, Any],
    tau: np.ndarray[Any, Any],
    max_iter: int,
    tol: float,
) -> _EmResult:
    """Dispatch the EM loop to the Mojo c-shared backend and rebuild NumPy outputs.

    Mirrors :func:`_run_go_gpfa_em` but, per the Mojo 0.26 FFI rules, hands every
    buffer to the kernel as a raw ``int64`` address rather than a typed pointer.
    """
    assert _mojo_gpfa_lib is not None
    n_neurons, n_bins = Y.shape
    n_latents = int(C0.shape[1])
    y_buf = np.ascontiguousarray(Y, dtype=np.float64).reshape(-1)
    c0_buf = np.ascontiguousarray(C0, dtype=np.float64).reshape(-1)
    d0_buf = np.ascontiguousarray(d0, dtype=np.float64)
    r0_buf = np.ascontiguousarray(np.diag(R0), dtype=np.float64)
    tau_buf = np.ascontiguousarray(tau, dtype=np.float64)
    x_out = np.zeros(n_latents * n_bins, dtype=np.float64)
    params_out = np.zeros(n_neurons * n_latents + 2 * n_neurons, dtype=np.float64)
    loglik_out = np.zeros(max_iter + 1, dtype=np.float64)
    check_batch_status(
        "gpfa_em_c",
        _mojo_gpfa_lib.gpfa_em_c(
            y_buf.ctypes.data,
            c0_buf.ctypes.data,
            d0_buf.ctypes.data,
            r0_buf.ctypes.data,
            tau_buf.ctypes.data,
            n_neurons,
            n_bins,
            n_latents,
            int(max_iter),
            float(tol),
            x_out.ctypes.data,
            params_out.ctypes.data,
            loglik_out.ctypes.data,
        ),
    )
    c_end = n_neurons * n_latents
    n_iter = int(loglik_out[0])
    return (
        x_out.reshape(n_latents, n_bins),
        params_out[:c_end].reshape(n_neurons, n_latents).copy(),
        params_out[c_end : c_end + n_neurons].copy(),
        np.diag(params_out[c_end + n_neurons : c_end + 2 * n_neurons].copy()),
        [float(v) for v in loglik_out[1 : 1 + n_iter]],
    )


def _gpfa_em_dispatch(
    Y: np.ndarray[Any, Any],
    C0: np.ndarray[Any, Any],
    d0: np.ndarray[Any, Any],
    R0: np.ndarray[Any, Any],
    tau: np.ndarray[Any, Any],
    max_iter: int,
    tol: float,
    backend: str,
) -> _EmResult:
    """Run the GPFA EM loop on the requested backend; ``auto`` selects the fastest.

    The deterministic initialisation (see :func:`gpfa_pca_init`) lets every backend
    share an identical starting point. The Rust, Julia, Go and Mojo backends bind the
    same ``gpfa_em`` contract and agree with the NumPy reference up to floating-point
    round-off.

    Backend selection under ``auto`` is data-driven (see
    ``benchmarks/results/bench_gpfa.json``). Every backend uses the structured
    Cholesky estimator (Woodbury identity + matrix-determinant lemma) on the
    ``n_state``-dimensional precision rather than the dense ``n_obs`` covariance, so
    the compiled paths are no longer bottlenecked on a large general solve: the Rust
    backend (``nalgebra`` Cholesky, no Python dispatch overhead) is the fastest
    measured path. ``auto`` therefore prefers Rust when the engine is present and
    falls back to the NumPy reference otherwise; Julia, Go and Mojo run on request.
    """
    if backend not in ("auto", "python", "rust", "julia", "go", "mojo"):
        raise ValueError(f"GPFA backend {backend!r} is not available")
    if backend in ("auto", "rust") and _rust_gpfa_em is not None:
        return _run_rust_gpfa_em(Y, C0, d0, R0, tau, max_iter, tol)
    if backend == "rust":
        raise RuntimeError("Rust GPFA backend is not available in this environment")
    if backend == "julia":
        if not _ensure_julia_gpfa():
            raise RuntimeError("Julia GPFA backend is not available")
        return _run_julia_gpfa_em(Y, C0, d0, R0, tau, max_iter, tol)
    if backend == "go":
        if not _ensure_go_gpfa():
            raise RuntimeError("Go GPFA backend is not available")
        return _run_go_gpfa_em(Y, C0, d0, R0, tau, max_iter, tol)
    if backend == "mojo":
        if not _ensure_mojo_gpfa():
            raise RuntimeError("Mojo GPFA backend is not available")
        return _run_mojo_gpfa_em(Y, C0, d0, R0, tau, max_iter, tol)
    return gpfa_em(Y, C0, d0, R0, tau, max_iter, tol)


def _bin_trains(
    trains: list[np.ndarray[Any, Any]], bin_ms: float, dt: float
) -> tuple[np.ndarray[Any, Any], float]:
    """Count spikes, shape ``(n_neurons, n_bins)``, and return the true bin width (ms) too."""
    bin_steps = max(1, steps_within(bin_ms, dt * 1000))
    binned = [bin_spike_train(t, bin_steps).astype(np.float64) for t in trains]
    min_bins = min(b.size for b in binned)
    return np.array([b[:min_bins] for b in binned]), bin_steps * dt * 1000


def gpfa(
    trains: list[np.ndarray[Any, Any]],
    n_latents: int = 3,
    bin_ms: float = 20.0,
    dt: float = 0.001,
    max_iter: int = 50,
    tol: float = 1e-4,
    seed: int = 42,
    backend: str = "auto",
) -> dict[str, Any]:
    """Extract smooth latent trajectories from parallel spike trains (Yu et al., 2009).

    The counts of the neurons in each bin are ``y = C x + d`` plus independent Gaussian
    noise. Every latent dimension of ``x`` is a Gaussian process whose correlation over a
    time ``t`` is ``exp(-t**2 / (2 tau**2))``. EM learns ``C``, ``d`` and the noise from the
    start values of :func:`gpfa_pca_init`. The timescales ``tau`` stay at two bins, whereas
    Yu et al. learn them, and the latents are not made orthogonal afterwards.

    Parameters
    ----------
    trains : list[np.ndarray[Any, Any]]
        Parallel spike trains, one value per step.
    n_latents : int, default=3
        Number of latent dimensions, at most one per neuron and one per bin.
    bin_ms : float, default=20.0
        Width of a bin (ms). The whole steps in it count, at least one.
    dt : float, default=0.001
        Length of a step (s).
    max_iter : int, default=50
        Largest number of EM iterations.
    tol : float, default=1e-4
        The iterations end when the log-likelihood changes by less than this.
    seed : int, default=42
        Without effect, because the start values are not random.
    backend : str, default="auto"
        ``"python"``, ``"rust"``, ``"julia"``, ``"go"`` or ``"mojo"``; ``"auto"`` takes the Rust
        engine where it is installed and NumPy otherwise.

    Returns
    -------
    dict[str, Any]
        ``trajectories`` with the shape ``(n_latents, n_bins)``, ``C``, ``d``, ``R``,
        ``log_likelihoods`` of the iterations and ``tau`` in ms.
    """
    del seed  # initialisation is deterministic; retained only for API compatibility
    n_neurons = len(trains)
    if n_neurons == 0:
        return {
            "trajectories": np.array([]),
            "C": np.array([]),
            "d": np.array([]),
            "R": np.array([]),
            "log_likelihoods": [],
            "tau": np.array([]),
        }

    Y, width_ms = _bin_trains(trains, bin_ms, dt)
    n_bins = Y.shape[1]
    n_latents = min(n_latents, n_neurons, n_bins)

    C0, d0, R0, tau = gpfa_pca_init(Y, n_latents, width_ms)
    x_post, C, d, R, log_liks = _gpfa_em_dispatch(
        Y, C0, d0, R0, tau / width_ms, max_iter, tol, backend
    )

    return {
        "trajectories": x_post,
        "C": C,
        "d": d,
        "R": R,
        "log_likelihoods": log_liks,
        "tau": tau,
    }


def gpfa_transform(
    new_trains: list[np.ndarray[Any, Any]],
    params: dict[str, Any],
    bin_ms: float = 20.0,
    dt: float = 0.001,
) -> np.ndarray[Any, Any]:
    """Infer the latent trajectories of new spike trains from fitted parameters.

    Parameters
    ----------
    new_trains : list[np.ndarray[Any, Any]]
        Trains of the same neurons in the same order.
    params : dict[str, Any]
        Result of :func:`gpfa`. Its ``tau`` is a time in ms, so another width of the bins keeps
        the smoothness of the latents. ``C`` and ``d`` describe counts in bins of the fit.
    bin_ms : float, default=20.0
        Width of a bin (ms). The whole steps in it count, at least one.
    dt : float, default=0.001
        Length of a step (s).

    Returns
    -------
    np.ndarray[Any, Any]
        Posterior means of the latents, shape ``(n_latents, n_bins)``; empty without trains
        or without fitted parameters.
    """
    C = params["C"]
    d = params["d"]
    R = params["R"]
    tau = params["tau"]

    n_neurons = len(new_trains)
    if n_neurons == 0 or C.size == 0:
        return np.array([])

    Y, width_ms = _bin_trains(new_trains, bin_ms, dt)
    n_bins = Y.shape[1]
    n_latents = C.shape[1]

    K_all = [_gp_kernel(n_bins, tau[j] / width_ms) for j in range(n_latents)]
    x_post, _ = _gpfa_e_step(Y, C, d, R, K_all)
    return x_post
