# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Generate reference states for the Rust fusion solver tests

using Random
include(joinpath(@__DIR__, "../../src/sc_neurocore/accel/julia/solvers/fusion_solver.jl"))

"""Record actual saved states. Reject truncated solutions and non-finite samples."""
function record(io, label, sol, times)
    @assert sol.t[end] == last(times)
    for t in times
        index = findfirst(==(t), sol.t)
        @assert !isnothing(index)
        state = sol.u[index]
        @assert all(isfinite, state)
        println(io, label, " ", t, " ", join(state, " "))
    end
end

"""Emit the same inputs and observation times consumed by fusion_traces.rs."""
function generate(io)
    for line in eachline(@__FILE__)
        startswith(line, "# SC-NeuroCore") && break
        println(io, line)
    end
    println(io, "# SC-NeuroCore — Julia fusion solver samples (model, time, state)")
    times = [0.1, 0.2, 0.5, 1.0]
    span = (0.0, last(times))
    record(io, "lif", solve_lif(tspan=span), times)
    for mode in (:RS, :IB, :CH, :FS)
        record(io, mode, solve_izhikevich(mode=mode, tspan=span), times)
    end
    hh = solve_hh(tspan=(0.0, 3.0))
    for (v, index, rate) in ((-40.0, 2, 1.0), (-55.0, 4, 0.1))
        for voltage in (prevfloat(v), v, nextfloat(v))
            du = zeros(4)
            hodgkin_huxley!(du, [voltage, 0.0, 0.0, 0.0], hh.prob.p, 0.0)
            @assert all(isfinite, du) && isapprox(du[index], rate; atol=1e-14)
        end
    end
    record(io, "hh", hh, [1.0, 2.0, 3.0])
    record(io, "fhn", solve_fhn(tspan=span), times)
    record(io, "adex", solve_adex(tspan=span), times)
    record(io, "ml", solve_morris_lecar(tspan=span), times)

    # The solver draws its frequencies and phases. Store both for Rust replay.
    Random.seed!(42)
    gamma = solve_gamma_oscillation(N=3, K=2.0, tspan=(0.0, 0.1))
    println(io, "omega 0 ", join(gamma.prob.p[2], " "))
    record(io, "gamma", gamma, [0.0, 0.1])

    # Distinct dynamics. The Rust tests check the differences explicitly.
    record(io, "equilibrium", solve_sc_equilibrium(tspan=span), [1.0])
    record(io, "pc", solve_predictive_coding(N=2, tspan=span), [0.0, 1.0])
    record(io, "homeostasis", solve_homeostasis(tspan=span), [1.0])
    record(io, "phase", solve_phase_field(N=3, tspan=span), [0.0, 1.0])
    for lag in (-1.0, 0.0, 1.0)
        println(io, "stdp ", lag, " ", only(compute_stdp_curve(dt_range=[lag])))
    end
end

generate(stdout)
