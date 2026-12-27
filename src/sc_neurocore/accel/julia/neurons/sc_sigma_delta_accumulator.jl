# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li

"""Retained SC bipolar sigma-delta accumulator."""
module SCSigmaDeltaAccumulatorAccel
export SCSigmaDeltaAccumulatorState,valid,step!,simulate
export SCSigmaDeltaAccumulatorCandidateError,SCSigmaDeltaAccumulatorConfigurationError,is_candidate_error,is_configuration_error

"""A refused state, parameter or input."""
struct SCSigmaDeltaAccumulatorConfigurationError <: Exception
    message::String
end

"""A computed value that left the range of the model."""
struct SCSigmaDeltaAccumulatorCandidateError <: Exception
    message::String
end

Base.showerror(io::IO, error::SCSigmaDeltaAccumulatorConfigurationError) = print(io, error.message)
Base.showerror(io::IO, error::SCSigmaDeltaAccumulatorCandidateError) = print(io, error.message)

is_configuration_error(error)::Bool = error isa SCSigmaDeltaAccumulatorConfigurationError
is_candidate_error(error)::Bool = error isa SCSigmaDeltaAccumulatorCandidateError

mutable struct SCSigmaDeltaAccumulatorState;sigma::Float64;v_threshold::Float64;end
SCSigmaDeltaAccumulatorState()=SCSigmaDeltaAccumulatorState(0.0,1.0)
valid(s::SCSigmaDeltaAccumulatorState)=isfinite(s.sigma)&&isfinite(s.v_threshold)&&s.v_threshold>0
function step!(s::SCSigmaDeltaAccumulatorState,current::Float64)::Int
    (!isfinite(current)||!valid(s))&&throw(SCSigmaDeltaAccumulatorConfigurationError("invalid SC SigmaDelta accumulator"));sigma=s.sigma+current;!isfinite(sigma)&&throw(SCSigmaDeltaAccumulatorCandidateError("SC SigmaDelta candidate became non-finite"));event=0
    if sigma>=s.v_threshold;sigma-=s.v_threshold;event=1;elseif sigma<=-s.v_threshold;sigma+=s.v_threshold;event=-1;end
    s.sigma=sigma;return event
end
"""Run a complete trace; the state and every current are checked before the first step."""
function simulate(currents::AbstractVector{<:Real},state::SCSigmaDeltaAccumulatorState)
    valid(state)||throw(SCSigmaDeltaAccumulatorConfigurationError("invalid SC SigmaDelta state or configuration"))
    all(isfinite,currents)||throw(SCSigmaDeltaAccumulatorConfigurationError("SC SigmaDelta currents must be finite"))
    sigma=Vector{Float64}(undef,length(currents));events=Vector{Int64}(undef,length(currents));for i in eachindex(currents);events[i]=step!(state,Float64(currents[i]));sigma[i]=state.sigma;end;return(;sigma,events,state)
end
simulate(currents::AbstractVector{<:Real};state::SCSigmaDeltaAccumulatorState=SCSigmaDeltaAccumulatorState())=simulate(currents,state)
end
