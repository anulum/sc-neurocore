# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Julia photonic crosstalk parity tests

using Test

include(joinpath(@__DIR__, "optics", "photonic_emitter.jl"))
using .PhotonicEmitterAccel

@testset "photonic crosstalk parity" begin
    metrics = analyze_pair(200.0, 50.0)
    @test metrics.coupling_coefficient_per_um ≈ 0.015593714868342372 atol = 1.0e-15 rtol = 0.0
    @test metrics.coupling_ratio ≈ 0.49428770428966934 atol = 1.0e-15 rtol = 0.0
    @test metrics.isolation_db ≈ 3.0602019274692 atol = 1.0e-15 rtol = 0.0
    @test analyze_pair(200.0, 0.0).isolation_db == 300.0

    single = analyze_bank(1, 200.0, 50.0)
    @test single.num_near_pairs == 0
    @test single.num_far_pairs == 0
    @test isinf(single.worst_isolation_db)

    pairs = analyze_pairs([PairSpec(0, 1, 200.0, 50.0), PairSpec(1, 2, 400.0, 50.0)])
    @test length(pairs) == 2
    @test pairs[1].coupling_ratio >= pairs[2].coupling_ratio

    two = analyze_bank(2, 200.0, 200.0)
    @test two.num_far_pairs == 0
    @test two.worst_isolation_db == two.adjacent.isolation_db
    @test two.mean_coupling_ratio == two.max_coupling_ratio == two.adjacent.coupling_ratio
    @test two.crosstalk_safe
    three = analyze_bank(3, 200.0, 200.0)
    @test three.worst_isolation_db == three.next_nearest.isolation_db
    @test three.max_coupling_ratio == three.next_nearest.coupling_ratio
    @test !three.crosstalk_safe
    large = analyze_bank(typemax(Int), 200.0, 200.0)
    near, far = Float64(typemax(Int) - 1), Float64(typemax(Int) - 2)
    expected = (near * two.adjacent.coupling_ratio + far * three.next_nearest.coupling_ratio) / (near + far)
    @test large.mean_coupling_ratio ≈ expected rtol=1.0e-14

    for (gap, length, wavelength, core, clad, isolation) in (
        (10000.0, 0.5, 1550.0, nextfloat(1.45), 1.45, 19.899117970202155),
        (10000.0, 0.5, 1550.0, 1.45000001, 1.45, 19.9588650514915),
        (10000.0, 0.5, 1550.0, 1.450001, 1.45, 20.496790473577267),
        (2e-306, 0.5, 1550.0, 1e308, 1.45, 26.929117048206642),
        (5e307, 0.5, 1550.0, 1e-307, 5e-308, 20.051058365528682),
        (0.02, 0.0005, 0.5, 3.48, 1.45, 16.992138939108894),
        (0.1, 0.0005, 0.5, 0.09, 0.04, 11.053984964651129),
    )
        bank = analyze_bank(3, gap, length, wavelength, core, clad)
        pair = only(analyze_pairs([PairSpec(0, 1, gap, length)], wavelength, core, clad))
        @test bank.worst_isolation_db ≈ isolation atol = 1.0e-12 rtol = 0.0
        @test bank.crosstalk_safe == (isolation > 20.0)
        @test pair.isolation_db == bank.worst_isolation_db
    end

    @test isempty(analyze_pairs(PairSpec[]))
    for (core, clad) in ((NaN, 1.45), (0.0, 1.45), (3.48, 0.0), (3.48, Inf))
        @test_throws DomainError analyze_pairs(PairSpec[], 1550.0, core, clad)
    end
    for gap in (-1.0, floatmax(Float64))
        @test_throws DomainError analyze_bank(3, gap, 10.0)
    end
    valid = PairSpec(0, 1, 0.02, 0.0005)
    for (gap, length_um) in ((-1.0, 1.0), (0.0, -1.0), (0.0, floatmax(Float64)))
        invalid = PairSpec(1, 2, gap, length_um)
        @test_throws DomainError analyze_pairs([valid, invalid], 1.0)
    end

    @test_throws DomainError analyze_pair(0.0, 0.0, Inf)
    @test_throws DomainError analyze_pair(0.0, 0.0, nextfloat(0.0))
    @test_throws DomainError analyze_pair(0.0, floatmax(Float64), 1.0)
    @test_throws DomainError analyze_pair(NaN, 10.0)
    @test_throws DomainError analyze_pair(200.0, -1.0)
    @test_throws DomainError analyze_pair(200.0, 10.0, 0.0)
    @test_throws DomainError analyze_pair(200.0, 10.0, 1550.0, 1.45, 1.45)
    @test_throws DomainError analyze_bank(0, 200.0, 10.0)
    @test_throws DomainError analyze_pairs([PairSpec(1, 1, 200.0, 10.0)])
end
