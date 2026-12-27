# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Julia acceleration for analysis/phi_estimation
#
# Integrated information of a time series (Barrett & Seth 2011) under the Gaussian
# assumption. Mutual information is a difference of covariance log-determinants
# taken from Cholesky factors. The dispatcher checks the data and turns a result of
# NaN into a refusal.

module PhiAccel

using Statistics, LinearAlgebra

# log|A| from a Cholesky factor, NaN unless A is positive definite.
function logdet_spd(a)
    factor = cholesky(Symmetric(a); check=false)
    return issuccess(factor) ? logdet(factor) : NaN
end

# Unbiased covariance of the rows with 1e-10 added to every variance.
covariance(rows) = cov(rows; dims=2) + 1e-10 * I

# Gaussian mutual information between the past and the present of the channels in
# `part`; the first half of the rows of `lagged` holds the past.
function information(lagged, part)
    present = part .+ size(lagged, 1) ÷ 2
    both = vcat(part, present)
    return 0.5 * (
        logdet_spd(lagged[part, part]) + logdet_spd(lagged[present, present]) -
        logdet_spd(lagged[both, both])
    )
end

# Differential entropy of a Gaussian with the covariance of the channels in `part`.
entropy(own, part) = 0.5 * (length(part) * log(2 * pi * exp(1)) + logdet_spd(own[part, part]))

"""
    phi_star(data, tau)

`phi` of the cut with the smallest `phi / K` for a `(n_channels, n_timesteps)` matrix, 0 where
the parts tell more than the whole, and `NaN` where a part has no entropy above zero.
"""
function phi_star(data_in, tau_in)
    data = Matrix{Float64}(data_in)
    tau = Int(tau_in)
    n, t = size(data)
    if n < 2 || 2 * tau >= t
        return 0.0
    end

    lagged = covariance(vcat(data[:, 1:(t - tau)], data[:, (1 + tau):t]))
    own = covariance(data)
    channels = collect(1:n)
    whole = information(lagged, channels)

    smallest, weakest = Inf, 0.0
    for cut in 1:(2^(n - 1) - 1)
        # Bit c - 2 of the cut puts channel c into the second part; channel 1 stays in the first.
        second = [((2 * cut) >> (c - 1)) & 1 == 1 for c in channels]
        parts = (channels[.!second], channels[second])
        phi = whole - information(lagged, parts[1]) - information(lagged, parts[2])
        # Two channels have a single cut, which needs no scale.
        scale = n > 2 ? min(entropy(own, parts[1]), entropy(own, parts[2])) : 1.0
        if isnan(phi) || !(scale > 0)
            return NaN
        end
        if phi / scale < smallest
            smallest, weakest = phi / scale, phi
        end
    end
    return max(0.0, weakest)
end

end # module PhiAccel
