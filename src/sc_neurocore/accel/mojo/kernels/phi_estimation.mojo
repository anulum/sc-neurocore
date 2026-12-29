# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Mojo Phi* (integrated information) backend
#
# Build:
#   cd src/sc_neurocore/accel/mojo/kernels
#   mojo build --emit shared-lib -o libphi.so phi_estimation.mojo
#
# Integrated information of a time series (Barrett & Seth 2011) under the Gaussian
# assumption. Mutual information is a difference of covariance log-determinants
# taken from Cholesky factors. The dispatcher checks the data and turns a result of
# NaN into a refusal. The lone result is returned through an output address
# (Mojo 0.26 @export: every array arg is a raw int64 address).

from std.memory import UnsafePointer, alloc
from std.math import log, sqrt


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


# Lower Cholesky factor L (row-major) of the SPD matrix `a`.
def _cholesky(a: F64Ptr, n: Int, l: F64Ptr):
    _zero(l, n * n)
    for j in range(n):
        var d = a[j * n + j]
        for k in range(j):
            d -= l[j * n + k] * l[j * n + k]
        var ljj = sqrt(d)
        l[j * n + j] = ljj
        var inv = 1.0 / ljj
        for i in range(j + 1, n):
            var s = a[i * n + j]
            for k in range(j):
                s -= l[i * n + k] * l[j * n + k]
            l[i * n + j] = s * inv


# log|A| = 2 Σ log Lᵢᵢ; the square root of a negative pivot makes it NaN.
def _logdet_spd(a: F64Ptr, n: Int) -> Float64:
    var l = _alloc(n * n)
    _cholesky(a, n, l)
    var s: Float64 = 0.0
    for i in range(n):
        s += log(l[i * n + i])
    _free(l)
    return 2.0 * s


# Unbiased (ddof=1) row covariance of `data` (n_rows × n_cols) with `eps` jitter on
# the diagonal, written row-major into `cov_out` (n_rows × n_rows).
def _covariance(data: F64Ptr, n_rows: Int, n_cols: Int, eps: Float64, cov_out: F64Ptr):
    var means = _alloc(n_rows)
    for i in range(n_rows):
        var s: Float64 = 0.0
        for t in range(n_cols):
            s += data[i * n_cols + t]
        means[i] = s / Float64(n_cols)
    var denom = Float64(n_cols - 1)
    if denom < 1.0:
        denom = 1.0
    for i in range(n_rows):
        for j in range(i + 1):
            var dot: Float64 = 0.0
            for t in range(n_cols):
                dot += data[i * n_cols + t] * data[j * n_cols + t]
            var v = (dot - Float64(n_cols) * means[i] * means[j]) / denom
            cov_out[i * n_rows + j] = v
            cov_out[j * n_rows + i] = v
        cov_out[i * n_rows + i] += eps
    _free(means)


# Log-determinant of the rows and columns `rows` (m of them) of `cov` (n × n).
def _block_logdet(cov: F64Ptr, n: Int, rows: List[Int]) -> Float64:
    var m = len(rows)
    var block = _alloc(m * m)
    for i in range(m):
        for j in range(m):
            block[i * m + j] = cov[rows[i] * n + rows[j]]
    var logdet = _logdet_spd(block, m)
    _free(block)
    return logdet


# Gaussian mutual information between the past and the present of the channels in
# `part`; `lagged` is the covariance (2n × 2n) of all pasts followed by all presents.
def _information(lagged: F64Ptr, n: Int, part: List[Int]) -> Float64:
    var present = List[Int]()
    var both = List[Int]()
    for i in range(len(part)):
        both.append(part[i])
    for i in range(len(part)):
        present.append(part[i] + n)
        both.append(part[i] + n)
    var apart = _block_logdet(lagged, 2 * n, part) + _block_logdet(lagged, 2 * n, present)
    return 0.5 * (apart - _block_logdet(lagged, 2 * n, both))


# Differential entropy of a Gaussian with the covariance of the channels in `part`.
def _entropy(own: F64Ptr, n: Int, part: List[Int]) -> Float64:
    var two_pi_e: Float64 = 17.079468445347132
    return 0.5 * (Float64(len(part)) * log(two_pi_e) + _block_logdet(own, n, part))


# phi of the cut with the smallest phi / K from the covariances of the lagged and
# of the plain data, NaN where a part has no entropy above zero.
def _weakest_cut(lagged: F64Ptr, own: F64Ptr, n: Int) -> Float64:
    var channels = List[Int]()
    for c in range(n):
        channels.append(c)
    var whole = _information(lagged, n, channels)
    var weakest: Float64 = 0.0
    var smallest: Float64 = 0.0
    for cut in range(1, 1 << (n - 1)):
        # Bit c - 1 of the cut puts channel c into the second part; channel 0 stays in the first.
        var first = List[Int]()
        var second = List[Int]()
        for c in range(n):
            if ((2 * cut) >> c) & 1 == 1:
                second.append(c)
            else:
                first.append(c)
        var phi = whole - _information(lagged, n, first) - _information(lagged, n, second)
        # Two channels have a single cut, which needs no scale.
        var scale: Float64 = 1.0
        if n > 2:
            var h1 = _entropy(own, n, first)
            var h2 = _entropy(own, n, second)
            scale = h1 if h1 < h2 else h2
            if h1 != h1 or h2 != h2 or scale <= 0.0:
                return sqrt(Float64(-1.0))
        if phi != phi:
            return phi
        if cut == 1 or phi / scale < smallest:
            smallest = phi / scale
            weakest = phi
    return weakest if weakest > 0.0 else 0.0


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
def phi_star_c(
    data_addr: Int, n_channels: Int, n_timesteps: Int, tau: Int, out_addr: Int
) -> Int:
    if (
        tau < 0
        or _unusable(data_addr, n_channels, n_timesteps)
        or _unusable(out_addr, 1)
    ):
        return 1

    var data = _ptr(data_addr)
    var out = _ptr(out_addr)
    var n = n_channels
    var t_len = n_timesteps
    if n < 2 or tau >= t_len - tau:
        out[0] = 0.0
        return 0

    var tp = t_len - tau
    var rows = _alloc(2 * n * tp)
    for i in range(n):
        for c in range(tp):
            rows[i * tp + c] = data[i * t_len + c]
            rows[(n + i) * tp + c] = data[i * t_len + tau + c]
    var eps: Float64 = 1e-10
    var lagged = _alloc(4 * n * n)
    _covariance(rows, 2 * n, tp, eps, lagged)
    var own = _alloc(n * n)
    _covariance(data, n, t_len, eps, own)
    out[0] = _weakest_cut(lagged, own, n)
    _free(rows)
    _free(lagged)
    _free(own)
    return 0
