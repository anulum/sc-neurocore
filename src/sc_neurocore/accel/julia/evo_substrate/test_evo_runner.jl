# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Julia unit tests for evo_runner

using Test

include("evo_runner.jl")
include("evo_substrate_bench.jl")

using .EvoSubstrateBench: benchmark_inputs, crossover_uniform, genomic_distance, point_mutation!

using .EvoRunner: XorShift64, XorShift64_seed, next_u64!, next_f64!,
    genome_default, compute_id!, to_vector, from_vector,
    MutationConfig, MutationEngine, mutate!,
    fitness_defaults, evaluate_fitness,
    FormalSafetyGuard, safety_defaults, check_safety!,
    extinction_new, check_extinction!,
    FitnessResult, Organism, hall_new, update_hof!, pareto_new, update_pareto!,
    evolve_run

@testset "The comparison uses nineteen values and fixed noise" begin
    left, right, mask, noise = benchmark_inputs()
    @test left ≈ collect(1:19) ./ 10
    @test right ≈ collect(1:19) ./ 5
    @test findall(!iszero, mask) == collect(2:2:18)
    @test noise == fill(0.01, 19)
end

@testset "The kernels preserve an empty input" begin
    left, right, mask, noise = benchmark_inputs(0)
    @test genomic_distance(left, right) == 0.0
    @test isempty(crossover_uniform(left, right, mask))
    @test isempty(point_mutation!(left, mask, noise))
end

@testset "The timing kernels select the second coordinate of each pair" begin
    for dimension in (1, 2, 19)
        left, right, mask, noise = benchmark_inputs(dimension)
        child = crossover_uniform(left, right, mask)
        mutated = point_mutation!(copy(left), mask, noise)

        @test findall(!iszero, mask) == collect(2:2:dimension)
        @test child[1:2:end] == right[1:2:end]
        @test child[2:2:end] == left[2:2:end]
        @test mutated[1:2:end] == left[1:2:end]
        selected = left[2:2:end]
        @test mutated[2:2:end] == selected .+ 0.01 .* (abs.(selected) .+ 1e-8)
    end
end

@testset "XorShift64 PRNG" begin
    r = XorShift64_seed(UInt64(7))
    # Compare to Python reference values (see benchmarks/bench_evo_substrate_multilang.py).
    v1 = next_u64!(r)
    v2 = next_u64!(r)
    @test v1 == UInt64(7575888327)
    @test v2 == UInt64(8070950887952051652)
    f = next_f64!(XorShift64_seed(UInt64(7)))
    @test 0.0 <= f < 1.0
    # Seed 0 must bump to the DEAD_BEEF fallback, not stay zero.
    r0 = XorShift64_seed(UInt64(0))
    @test r0.state == UInt64(0xDEAD_BEEF_CAFE_BABE)
end

@testset "Genome to_vector / from_vector roundtrip" begin
    g = genome_default()
    g.topology.num_neurons = Int32(64)
    g.neuron.tau_fast = 7.5
    g.plasticity.stdp_lr = 0.02
    v = to_vector(g)
    back = from_vector(v, g.generation)
    @test back.topology.num_neurons == Int32(64)
    @test abs(back.neuron.tau_fast - 7.5) < 1e-12
    @test abs(back.plasticity.stdp_lr - 0.02) < 1e-12
end

@testset "Topology counts cannot wrap or overflow before selection" begin
    v = to_vector(genome_default())
    v[1], v[2], v[5] = floatmax(Float64), 1e100, Inf
    parent = from_vector(v, Int32(0))
    @test parent.topology.num_neurons == typemax(Int32)
    @test parent.topology.num_layers == typemax(Int32)
    @test parent.topology.bitstream_length == typemax(Int32)
    for (structural, duplicate) in ((1.0, 0.0), (0.0, 1.0))
        cfg = MutationConfig(0.0, 0.0, structural, duplicate, 0.0, Int32(1024), Int32(4))
        child, _ = mutate!(MutationEngine(cfg, XorShift64_seed(UInt64(2))), parent)
        @test child.topology.num_neurons == Int32(1024)
        @test child.topology.num_layers == (duplicate == 1.0 ? 10 : typemax(Int32))
    end
    v[1], v[2], v[5] = -Inf, -1e100, -floatmax(Float64)
    low = from_vector(v, Int32(0))
    @test low.topology.num_neurons == 2
    @test low.topology.num_layers == 1
    @test low.topology.bitstream_length == 32
end

@testset "Genome id is 12 hex chars and deterministic" begin
    g1 = genome_default()
    g2 = genome_default()
    compute_id!(g1)
    compute_id!(g2)
    @test g1.genome_id == g2.genome_id
    @test length(g1.genome_id) == 12
end

@testset "Fitness components match the Rust reference formula" begin
    g = genome_default()
    g.topology.num_neurons = Int32(32)
    g.topology.num_layers = Int32(2)
    g.topology.bitstream_length = Int32(256)
    spec = fitness_defaults()
    f = evaluate_fitness(spec, g)
    # accuracy = 0.5 + 0.01·32/32 = 0.51
    @test abs(f.accuracy - 0.51) < 1e-9
    # energy = 1 − 0.5·32/1024 − 0.5·256/1024 = 0.859375
    @test abs(f.energy_score - 0.859375) < 1e-9
    # latency = 1 − 2/10 = 0.8
    @test abs(f.latency_score - 0.8) < 1e-9
end

@testset "FormalSafetyGuard rejects oversized genomes" begin
    guard = FormalSafetyGuard(safety_defaults(), 0, 0)
    g = genome_default()
    g.topology.num_neurons = Int32(4096)
    @test !check_safety!(guard, g)
    @test guard.rejected == 1
end

"""Small industrial population shared by the end-to-end runner tests."""
function industrial_config()
    Dict(
        "seed" => 11, "pop_size" => 8, "n_generations" => 5,
        "elitism" => 1, "survival_fraction" => 0.5, "tournament_size" => 3,
        "crossover_prob" => 0.3, "max_age" => 20, "hall_of_fame_size" => 5,
        "stagnation_gens" => 10, "extinction_kill_fraction" => 0.9,
        "mutation" => Dict(
            "point_rate" => 0.2, "point_sigma" => 0.05,
            "structural_rate" => 0.05, "duplication_rate" => 0.01,
            "swap_rate" => 0.02, "max_neurons" => 1024, "min_neurons" => 4,
        ),
        "fitness" => Dict(
            "accuracy_bias" => 0.5, "accuracy_neuron_coef" => 0.01,
            "w_accuracy" => 0.5, "w_energy" => 0.3, "w_latency" => 0.2,
        ),
        "safety_bounds" => Dict(
            "max_neurons" => 1024, "min_neurons" => 4, "max_layers" => 16,
            "max_bitstream" => 4096, "min_bitstream" => 32, "max_connectivity" => 1.0,
        ),
        "industrial_mode" => true,
    )
end

@testset "evolve_run is deterministic under fixed seed" begin
    cfg = industrial_config()
    a = evolve_run(cfg)
    b = evolve_run(cfg)
    @test a["total_replications"] == b["total_replications"]
    @test length(a["final_population"]) == length(b["final_population"])
    a_ids = [g["genome_id"] for g in a["final_population"]]
    b_ids = [g["genome_id"] for g in b["final_population"]]
    @test a_ids == b_ids
end

@testset "Only finite fitness statistics enter the result" begin
    cfg = industrial_config()
    cfg["industrial_mode"] = false
    cfg["pop_size"] = 4
    cfg["n_generations"] = 1
    fitness = cfg["fitness"]
    fitness["accuracy_neuron_coef"] = 0.0
    fitness["accuracy_bias"] = 1e308
    fitness["w_accuracy"] = 2.0
    @test_throws "non-finite best_fitness at generation 1" evolve_run(cfg)
    fitness["w_accuracy"] = 1.0
    @test_throws "non-finite mean_fitness at generation 1" evolve_run(cfg)
    fitness["accuracy_neuron_coef"] = 1e308
    fitness["w_accuracy"] = 0.0
    @test_throws "non-finite mean_fitness at generation 1" evolve_run(cfg)
    fitness["accuracy_neuron_coef"] = 0.0
    fitness["accuracy_bias"] = 1e100
    fitness["w_accuracy"] = 1.0
    stats = only(evolve_run(cfg)["stats_per_generation"])
    @test stats["best_fitness"] == stats["mean_fitness"] == 1e100
end

@testset "A genome stands once among the best" begin
    function organism(id, composite, accuracy, latency)
        g = genome_default()
        g.genome_id = id
        Organism(g, FitnessResult(id, accuracy, 0.0, latency, composite), true, Int32(0))
    end
    hall = hall_new(2)
    steps = [("a", 0.5, true), ("a", 0.4, false), ("a", 0.5, false), ("a", 0.7, true),
             ("b", 0.1, true), ("c", 0.05, false)]
    for (id, fitness, entered) in steps
        @test update_hof!(hall, organism(id, fitness, 0.0, 0.0)) == entered
    end
    @test [(f, g.genome_id) for (f, g) in hall.entries] == [(0.7, "a"), (0.1, "b")]
    front = pareto_new()
    @test update_pareto!(front, organism("a", 0.0, 0.5, 0.0))
    @test update_pareto!(front, organism("b", 0.0, 0.4, 0.9))
    @test update_pareto!(front, organism("a", 0.0, 0.5, 0.0))
    @test [o.genome.genome_id for o in front.front] == ["b", "a"]
    @test !update_pareto!(front, organism("a", 0.0, 0.3, 0.0))
    @test [o.genome.genome_id for o in front.front] == ["b"]
end

@testset "Survivors of an extinction have a whole window" begin
    detector = extinction_new(3, 0.9)
    @test [check_extinction!(detector, 0.5) for _ in 1:9] == repeat([false, false, true], 3)
    @test detector.extinction_count == 3
end

println("Julia evo_runner unit tests: all passed")
