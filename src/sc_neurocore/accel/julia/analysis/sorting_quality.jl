# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Julia acceleration for analysis/sorting_quality
#
# Mahalanobis cluster-quality metrics (Harris et al. 2001; Schmitzer-Torbert et
# al. 2005). The squared Mahalanobis distance uses the native LAPACK Cholesky
# factor of the regularised cluster covariance (the covariance is never inverted
# explicitly), matching the NumPy, Rust, Go and Mojo backends within float64
# round-off.

module SortingQualityAccel

using Statistics, LinearAlgebra

"""
    _mahalanobis_sq(cluster, noise) -> Vector{Float64}

Squared Mahalanobis distances of each row of `noise` (n_noise × d) from the
`cluster` mean (n_cluster × d), via the Cholesky factor of the jitter-regularised
cluster covariance.
"""
function _mahalanobis_sq(cluster, noise)
    cl = Matrix{Float64}(cluster)
    ns = Matrix{Float64}(noise)
    d = size(cl, 2)
    mu = vec(mean(cl; dims = 1))
    covm = cov(cl; dims = 1) + 1e-8 * Matrix{Float64}(I, d, d)
    chol = cholesky(Symmetric(covm))
    n_noise = size(ns, 1)
    out = Vector{Float64}(undef, n_noise)
    @inbounds for i in 1:n_noise
        z = chol.L \ (vec(ns[i, :]) .- mu)
        out[i] = sum(abs2, z)
    end
    return out
end

"""Isolation distance (Harris et al. 2001)."""
function isolation_distance(cluster, noise)
    n_c = size(cluster, 1)
    if n_c < 2 || size(noise, 1) < n_c
        return NaN
    end
    mah = sort(_mahalanobis_sq(cluster, noise))
    return n_c <= length(mah) ? mah[n_c] : mah[end]
end

"""
    _chi_squared_tail(x, dof) -> Float64

Probability that a chi-squared variable with `dof` degrees of freedom exceeds `x`. With `a = dof / 2`
and `y = x / 2` it is `Q(a, y)`, built up from `Q(1, y) = exp(-y)` or `Q(1/2, y) = erfc(√y)` by
`Q(a + 1, y) = Q(a, y) + y^a exp(-y) / Γ(a + 1)`: equations 8.4.5, 8.4.6 and 8.8.6 of the Digital
Library of Mathematical Functions. Logarithms of the terms keep them in range for many degrees of
freedom. The error function comes from the C library, as Julia's standard library has none.
"""
function _chi_squared_tail(x::Float64, dof::Int)
    y = 0.5 * x
    if iseven(dof)
        tail, log_term, a = exp(-y), log(y) - y, 1.0
    else
        tail = @ccall erfc(sqrt(y)::Cdouble)::Cdouble
        log_term, a = 0.5 * log(4.0 * y / pi) - y, 0.5
    end
    while a < 0.5 * dof
        tail += exp(log_term)
        a += 1.0
        log_term += log(y / a)
    end
    return min(tail, 1.0)
end

"""
L-ratio cluster quality (Schmitzer-Torbert et al. 2005): the sum over the noise spikes of the
probability that a spike of a normal cluster lies at least as far from the centre, over the number
of cluster spikes.
"""
function l_ratio(cluster, noise)
    n_c = size(cluster, 1)
    if n_c < 2 || size(noise, 1) == 0
        return NaN
    end
    d = size(cluster, 2)
    return sum(m -> _chi_squared_tail(m, d), _mahalanobis_sq(cluster, noise)) / n_c
end

end # module SortingQualityAccel
