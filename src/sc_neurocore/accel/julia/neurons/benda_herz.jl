# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Julia Benda-Herz adaptation runtime

module BendaHerzAccel

export BendaHerzNeuronState, step!, reset!, valid, simulate
export BendaHerzCandidateError, BendaHerzConfigurationError, is_candidate_error, is_configuration_error

"""A refused parameter, initial state or current."""
struct BendaHerzConfigurationError <: Exception
    message::String
end

"""A state within a step that left the range of the model."""
struct BendaHerzCandidateError <: Exception
    message::String
end

Base.showerror(io::IO, error::BendaHerzConfigurationError) = print(io, error.message)
Base.showerror(io::IO, error::BendaHerzCandidateError) = print(io, error.message)

is_configuration_error(error)::Bool = error isa BendaHerzConfigurationError
is_candidate_error(error)::Bool = error isa BendaHerzCandidateError

"""State and parameters for Benda-Herz equations (8) and (45)."""
mutable struct BendaHerzNeuronState
    a::Float64
    phase::Float64
    onset_gain::Float64
    rheobase::Float64
    adaptation_slope::Float64
    tau_a::Float64
    dt::Float64
end

BendaHerzNeuronState() = BendaHerzNeuronState(0.0, 0.0, 60.0, 0.0, 0.1, 100.0, 0.1)

function valid(s::BendaHerzNeuronState)::Bool
    isfinite(s.a) && s.a >= 0.0 && isfinite(s.phase) && 0.0 <= s.phase < 1.0 &&
        isfinite(s.onset_gain) && s.onset_gain > 0.0 && isfinite(s.rheobase) &&
        isfinite(s.adaptation_slope) && s.adaptation_slope >= 0.0 &&
        isfinite(s.tau_a) && s.tau_a > 0.0 && isfinite(s.dt) && s.dt > 0.0
end

"""
Return the derivatives of adaptation and phase, not a number for a stage that is not finite.

A stage below zero counts as zero: adaptation is never negative.
"""
function rhs(s::BendaHerzNeuronState, stage::Float64, current::Float64)
    a = max(stage, 0.0)
    isfinite(stage) && isfinite(current - a) || return (NaN, NaN)
    rate = s.onset_gain * sqrt(max(current - a - s.rheobase, 0.0))
    ((s.adaptation_slope * rate - a) / s.tau_a, rate / 1000.0)
end

"""Advance one candidate-first RK4 sample; return the phase event, or -1 without a change for a refusal."""
function step!(s::BendaHerzNeuronState, current::Float64=0.0)::Int
    valid(s) && isfinite(current) || return -1
    k1a, k1p = rhs(s, s.a, current)
    k2a, k2p = rhs(s, s.a + 0.5*s.dt*k1a, current)
    k3a, k3p = rhs(s, s.a + 0.5*s.dt*k2a, current)
    k4a, k4p = rhs(s, s.a + s.dt*k3a, current)
    scale = s.dt / 6.0
    next_a = s.a + scale*(k1a + 2k2a + 2k3a + k4a)
    next_phase = s.phase + scale*(k1p + 2k2p + 2k3p + k4p)
    isfinite(next_a) && next_a >= 0.0 && isfinite(next_phase) && 0.0 <= next_phase < 2.0 || return -1
    s.a = next_a
    if next_phase >= 1.0
        s.phase = 0.0
        return 1
    end
    s.phase = next_phase
    0
end

function reset!(s::BendaHerzNeuronState)::Nothing
    s.a = 0.0
    s.phase = 0.0
    nothing
end

"""
Return complete adaptation, phase, and event traces.

A `BendaHerzConfigurationError` refuses the state, a parameter or a current before the first step, a
`BendaHerzCandidateError` a state that the recurrence reaches.
"""
function simulate(currents::AbstractVector{Float64}; state::BendaHerzNeuronState=BendaHerzNeuronState())
    valid(state) || throw(BendaHerzConfigurationError("Benda-Herz rejected configuration"))
    all(isfinite, currents) || throw(BendaHerzConfigurationError("Benda-Herz rejected current"))
    adaptation = Vector{Float64}(undef, length(currents))
    phases = Vector{Float64}(undef, length(currents))
    events = Vector{Int64}(undef, length(currents))
    for index in eachindex(currents)
        event = step!(state, currents[index])
        event < 0 && throw(BendaHerzCandidateError("Benda-Herz rejected RK4 candidate"))
        events[index] = event
        adaptation[index] = state.a
        phases[index] = state.phase
    end
    (; adaptation, phases, events, state)
end

"""Return the traces from a state and parameters in the order of the fields of `BendaHerzNeuronState`."""
simulate(currents::AbstractVector{Float64}, configuration::Vararg{Float64,7}) =
    simulate(currents; state=BendaHerzNeuronState(configuration...))

end
