# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Mojo sorting-quality backend
#
# Build:
#   cd src/sc_neurocore/accel/mojo/kernels
#   mojo build --emit shared-lib -o libsorting_quality.so sorting_quality.mojo
#
# Mahalanobis cluster-quality metrics (Harris et al. 2001; Schmitzer-Torbert et
# al. 2005). The squared Mahalanobis distance is evaluated through the Cholesky
# factor of the regularised cluster covariance with a forward substitution
# (mah = ‖L⁻¹(x-μ)‖²) — the covariance is never inverted — matching the NumPy,
# Rust, Julia and Go backends within float64 round-off. Each scalar result is
# returned through an output address (Mojo 0.26 @export: every array arg is a raw
# int64 address).

from std.ffi import external_call
from std.memory import UnsafePointer, alloc
from std.math import erfc, pi, sqrt


comptime F64Ptr = UnsafePointer[Float64, MutAnyOrigin]


@always_inline
def _ptr(addr: Int) -> F64Ptr:
    return F64Ptr(unsafe_from_address=addr)


def _alloc(n: Int) -> F64Ptr:
    var raw = alloc[Float64](n)
    return F64Ptr(unsafe_from_address=Int(raw))


def _free(p: F64Ptr):
    var raw = UnsafePointer[Float64, MutExternalOrigin](unsafe_from_address=Int(p))
    raw.free()


def _zero(p: F64Ptr, n: Int):
    for i in range(n):
        p[i] = 0.0


@always_inline
def _nan() -> Float64:
    # IEEE 0/0 = NaN; the runtime variable prevents constant folding.
    var z: Float64 = 0.0
    return z / z


# Lower Cholesky factor L (row-major) of the SPD matrix `a`.
def _cholesky(a: F64Ptr, n: Int, l: F64Ptr):
    _zero(l, n * n)
    for j in range(n):
        var d = a[j * n + j]
        for k in range(j):
            d -= l[j * n + k] * l[j * n + k]
        if d <= 0.0:
            d = 1e-300
        var ljj = sqrt(d)
        l[j * n + j] = ljj
        var inv = 1.0 / ljj
        for i in range(j + 1, n):
            var s = a[i * n + j]
            for k in range(j):
                s -= l[i * n + k] * l[j * n + k]
            l[i * n + j] = s * inv


# Unbiased (ddof=1) feature covariance of `data` (n_rows × d) over its rows, with
# `eps` jitter on the diagonal, written row-major into `cov_out` (d × d).
def _feature_covariance(data: F64Ptr, n_rows: Int, d: Int, eps: Float64, cov_out: F64Ptr):
    var means = _alloc(d)
    for j in range(d):
        means[j] = 0.0
    for i in range(n_rows):
        for j in range(d):
            means[j] += data[i * d + j]
    for j in range(d):
        means[j] /= Float64(n_rows)
    var denom = Float64(n_rows - 1)
    if denom < 1.0:
        denom = 1.0
    _zero(cov_out, d * d)
    for i in range(n_rows):
        for j in range(d):
            var dj = data[i * d + j] - means[j]
            for k in range(j, d):
                cov_out[j * d + k] += dj * (data[i * d + k] - means[k])
    for j in range(d):
        for k in range(j, d):
            cov_out[j * d + k] /= denom
            cov_out[k * d + j] = cov_out[j * d + k]
        cov_out[j * d + j] += eps
    _free(means)


# Squared Mahalanobis distances of each row of `points` (n_pts × d) from the
# cluster mean, via the Cholesky factor of the cluster covariance.
def _mahalanobis_sq(
    cluster: F64Ptr, n_cluster: Int, points: F64Ptr, n_pts: Int, d: Int, dst: F64Ptr
):
    var mu = _alloc(d)
    for j in range(d):
        mu[j] = 0.0
    for i in range(n_cluster):
        for j in range(d):
            mu[j] += cluster[i * d + j]
    for j in range(d):
        mu[j] /= Float64(n_cluster)

    var cov = _alloc(d * d)
    _feature_covariance(cluster, n_cluster, d, 1e-8, cov)
    var l = _alloc(d * d)
    _cholesky(cov, d, l)

    var z = _alloc(d)
    for p in range(n_pts):
        for j in range(d):
            var s = points[p * d + j] - mu[j]
            for k in range(j):
                s -= l[j * d + k] * z[k]
            z[j] = s / l[j * d + j]
        var m: Float64 = 0.0
        for j in range(d):
            m += z[j] * z[j]
        dst[p] = m

    _free(mu)
    _free(cov)
    _free(l)
    _free(z)


# Insertion sort of `a` (length n) in place — n is the noise count.
def _sort(a: F64Ptr, n: Int):
    for i in range(1, n):
        var key = a[i]
        var j = i - 1
        while j >= 0 and a[j] > key:
            a[j + 1] = a[j]
            j -= 1
        a[j + 1] = key


# Exponential and logarithm of the C library: those of Mojo's own library are exact to about 1e-10
# only, which the sum over many degrees of freedom would raise further.
@always_inline
def _exp(x: Float64) -> Float64:
    return external_call["exp", Float64](x)


@always_inline
def _log(x: Float64) -> Float64:
    return external_call["log", Float64](x)


# Probability that a chi-squared variable with `dof` degrees of freedom exceeds `x`. With a = dof / 2
# and y = x / 2 it is Q(a, y), built up from Q(1, y) = exp(-y) or Q(1/2, y) = erfc(sqrt(y)) by
# Q(a + 1, y) = Q(a, y) + y^a exp(-y) / Gamma(a + 1): equations 8.4.5, 8.4.6 and 8.8.6 of the Digital
# Library of Mathematical Functions. Logarithms of the terms keep them in range for many degrees.
def _chi_squared_tail(x: Float64, dof: Int) -> Float64:
    var y = 0.5 * x
    var tail = _exp(-y)
    var log_term = _log(y) - y
    var a: Float64 = 1.0
    if dof % 2 == 1:
        tail = erfc(sqrt(y))
        log_term = 0.5 * _log(4.0 * y / pi) - y
        a = 0.5
    while a < 0.5 * Float64(dof):
        tail += _exp(log_term)
        a += 1.0
        log_term += _log(y / a)
    return min(tail, 1.0)


def _unusable(address: Int, *extents: Int) -> Bool:
    """Return whether no buffer with these extents can start at the address of a C caller.

    An extent is negative, the buffer exceeds the address range, or it has elements and its
    address is NULL. A buffer without elements needs no address.
    """
    var count = 1
    for extent in extents:
        if extent < 0 or (extent > 0 and count > Int.MAX // 8 // extent):
            return True
        count *= extent
    return address == 0 and count > 0


@export
def isolation_distance_c(
    cluster_addr: Int,
    n_cluster: Int,
    noise_addr: Int,
    n_noise: Int,
    d: Int,
    out_addr: Int,
) -> Int:
    if (
        _unusable(cluster_addr, n_cluster, d)
        or _unusable(noise_addr, n_noise, d)
        or _unusable(out_addr, 1)
    ):
        return 1

    var dst = _ptr(out_addr)
    if n_cluster < 2 or n_noise < n_cluster or d == 0:
        dst[0] = _nan()
        return 0
    var cluster = _ptr(cluster_addr)
    var noise = _ptr(noise_addr)

    var mah = _alloc(n_noise)
    _mahalanobis_sq(cluster, n_cluster, noise, n_noise, d, mah)
    _sort(mah, n_noise)
    if n_cluster - 1 < n_noise:
        dst[0] = mah[n_cluster - 1]
    else:
        dst[0] = mah[n_noise - 1]
    _free(mah)
    return 0


@export
def l_ratio_c(
    cluster_addr: Int,
    n_cluster: Int,
    noise_addr: Int,
    n_noise: Int,
    d: Int,
    out_addr: Int,
) -> Int:
    if (
        _unusable(cluster_addr, n_cluster, d)
        or _unusable(noise_addr, n_noise, d)
        or _unusable(out_addr, 1)
    ):
        return 1

    var dst = _ptr(out_addr)
    if n_cluster < 2 or n_noise == 0 or d == 0:
        dst[0] = _nan()
        return 0
    var cluster = _ptr(cluster_addr)
    var noise = _ptr(noise_addr)

    var mah = _alloc(n_noise)
    _mahalanobis_sq(cluster, n_cluster, noise, n_noise, d, mah)
    var s: Float64 = 0.0
    for i in range(n_noise):
        s += _chi_squared_tail(mah[i], d)
    _free(mah)
    dst[0] = s / Float64(n_cluster)
    return 0
