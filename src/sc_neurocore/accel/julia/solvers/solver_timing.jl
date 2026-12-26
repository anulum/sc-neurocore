# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — timing of Julia solver cases

"""
Time solver cases and read how many solves of each case a run was asked for.

The file loads nothing outside the standard library, so it also serves programs
that do not need DifferentialEquations.jl.
"""

using Printf

"""Solves of each case that a run times when nothing else is asked for."""
const DEFAULT_SOLVES = 100

"""Return the number of timed solves that the command-line `arguments` ask for."""
function solve_count(arguments)
    isempty(arguments) && return DEFAULT_SOLVES
    count = length(arguments) == 1 ? tryparse(Int, only(arguments)) : nothing
    if isnothing(count) || count < 1
        throw(ArgumentError("expected one positive number of solves, got $(join(arguments, ' '))"))
    end
    return count
end

"""Solve each `(name, solver)` once to compile it, then time `solves` more and print their mean."""
function time_cases(io::IO, cases, solves::Integer)
    for (name, solver) in cases
        solver()
        started = time_ns()
        for _ in 1:solves
            solver()
        end
        elapsed_ms = (time_ns() - started) / 1e6
        @printf(io, "%-25s  %8.3f ms/solve\n", name, elapsed_ms / solves)
    end
end
