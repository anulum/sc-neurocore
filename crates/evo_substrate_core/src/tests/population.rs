// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
// © Code 2020–2027 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Evolution results for small and depleted populations

//! Exercise the exported runner, including generations with no parents.

use crate::runner::{
    evolve_run, EvolveConfig, EvolveResult, ExtinctionDetector, FitnessResult, Genome, HallOfFame,
    LineageTracker, MutationConfig, MutationEngine, MutationType, Organism, ParetoFront,
    SafetyBounds, XorShift64,
};

#[test]
fn a_zero_uniform_draw_gives_a_finite_gaussian_sample() {
    // The first raw value is one, which rounds down to zero at 53 bits.
    let seed = 0xbe6d_f32f_185a_864d;
    let mut uniforms = XorShift64::seed_from_u64(seed);
    assert_eq!(uniforms.next_f64(), 0.0);
    let angle = uniforms.next_f64();

    let mut samples = XorShift64::seed_from_u64(seed);
    // With this angle the cosine rounds to one. The lower limit of
    // 1e-300 bounds the radius at sqrt(600 * ln(10)).
    assert!(angle > 0.0 && angle < 1e-10);
    let normal = samples.next_normal(-2.0, 0.5);
    let expected = -2.0 + 0.5 * (600.0 * std::f64::consts::LN_10).sqrt();
    assert!((normal - expected).abs() < 1e-13);
    assert_eq!(samples.next_u64(), uniforms.next_u64());
}

#[test]
fn a_zero_seed_still_generates_distinct_reproducible_offspring() {
    let config = EvolveConfig {
        seed: 0,
        n_generations: 1,
        crossover_prob: 0.0,
        mutation: MutationConfig {
            point_rate: 1.0,
            structural_rate: 0.0,
            duplication_rate: 0.0,
            swap_rate: 0.0,
            ..Default::default()
        },
        ..Default::default()
    };
    let first = evolve_run(&config);
    let repeated = evolve_run(&config);
    assert!(first.total_replications >= 2);
    let children = &first.lineage[config.pop_size..];
    assert_ne!(children[0].genome_id, children[1].genome_id);
    assert_eq!(
        serde_json::to_value(&first.lineage).unwrap(),
        serde_json::to_value(&repeated.lineage).unwrap()
    );
}

#[test]
fn a_recorded_mutation_uses_the_same_name_as_the_wire_format() {
    let mut history = LineageTracker::default();
    let organism = Organism::new(Genome::default(), 0);
    for (kind, expected) in [
        (MutationType::Point, "point"),
        (MutationType::Structural, "structural"),
        (MutationType::Duplication, "duplication"),
        (MutationType::Swap, "swap"),
        (MutationType::Identity, "identity"),
    ] {
        history.record(&organism, kind.as_str());
        let entry = history.records.last().unwrap();
        assert_eq!(entry.mutation_type, expected);
        let encoded = serde_json::to_string(&entry.mutation_type).unwrap();
        assert_eq!(
            serde_json::from_str::<MutationType>(&encoded).unwrap(),
            kind
        );
    }
}

#[test]
fn only_completed_evaluations_can_enter_either_ranking() {
    let mut hall = HallOfFame::new(1);
    let mut pareto = ParetoFront::default();
    let mut candidate = Organism::new(Genome::default(), 0);
    assert!(!hall.update(&candidate));
    assert!(!pareto.update(&candidate));
    assert!(hall.entries.is_empty());
    assert!(pareto.front.is_empty());

    candidate.fitness = Some(FitnessResult {
        composite: 0.75,
        accuracy: 0.8,
        energy_score: 0.7,
        latency_score: 0.7,
        ..Default::default()
    });
    assert!(hall.update(&candidate));
    assert!(pareto.update(&candidate));
    assert_eq!(hall.entries[0].0, 0.75);
    assert_eq!(pareto.front.len(), 1);
    assert_eq!(pareto.front[0].fitness.as_ref().unwrap().accuracy, 0.8);

    let mut history = LineageTracker::default();
    history.record(&candidate, MutationType::Identity.as_str());
    assert_eq!(history.records[0].fitness, 0.75);
}

#[test]
fn an_existing_pending_candidate_cannot_dominate_a_measured_one() {
    let mut pending = Organism::new(Genome::default(), 1);
    pending.genome.genome_id = "pending".into();
    let mut front = ParetoFront {
        front: vec![pending],
    };
    let mut measured = Organism::new(Genome::default(), 2);
    measured.fitness = Some(FitnessResult {
        composite: 0.9,
        accuracy: 1.0,
        energy_score: 0.8,
        latency_score: 0.8,
        ..Default::default()
    });
    assert!(front.update(&measured));
    assert_eq!(front.front.len(), 2);
    assert_eq!(front.front[0].birth_generation, 1);
    assert!(front.front[0].fitness.is_none());
    assert_eq!(front.front[1].fitness.as_ref().unwrap().composite, 0.9);
}

#[test]
fn retired_parents_leave_room_for_larger_and_more_expensive_descendants() {
    let result = evolve_run(&EvolveConfig {
        pop_size: 4,
        n_generations: 3,
        max_age: 1,
        crossover_prob: 0.0,
        mutation: MutationConfig {
            structural_rate: 0.0,
            duplication_rate: 1.0,
            ..Default::default()
        },
        ..Default::default()
    });
    for stats in &result.stats_per_generation {
        assert_eq!(
            (stats.killed, stats.children, stats.population_size),
            (2, 2, 4)
        );
    }
    // Cohort two has 36 neurons, 4 layers and 388 connections. Only the
    // fraction above twice the seed's 206 cost units incurs a penalty.
    let raw = 0.5 * 0.51125 + 0.3 * (1.0 - 146.0 / 1024.0) + 0.2 * 0.6;
    let expected = raw - 0.1 * (680.0 / 206.0 - 2.0);
    let third = &result.stats_per_generation[2];
    assert!((third.mean_fitness - expected).abs() < 1e-15);
    assert_eq!(third.best_fitness, third.mean_fitness);
    let sizes: Vec<_> = result
        .final_population
        .iter()
        .map(|genome| genome.topology.num_neurons)
        .collect();
    assert_eq!(sizes, [36, 36, 54, 54]);
}

#[test]
fn extinction_does_not_count_retired_parents_twice() {
    let result = evolve_run(&EvolveConfig {
        pop_size: 4,
        n_generations: 1,
        max_age: 0,
        stagnation_gens: 1,
        extinction_kill_fraction: 1.0,
        ..Default::default()
    });
    let stats = &result.stats_per_generation[0];
    assert_eq!((stats.killed, stats.children, stats.extinctions), (4, 0, 1));
    assert_eq!(result.hall_of_fame.len(), 1); // four equal seeds
    assert!(result.final_population.is_empty());
}

#[test]
fn oversized_tournament_uses_both_survivors_and_counts_each_pair_once() {
    let result = evolve_run(&EvolveConfig {
        seed: 7,
        pop_size: 4,
        n_generations: 1,
        tournament_size: 3,
        crossover_prob: 0.0,
        mutation: MutationConfig {
            structural_rate: 0.0,
            duplication_rate: 1.0,
            ..Default::default()
        },
        ..Default::default()
    });
    let stats = &result.stats_per_generation[0];
    assert_eq!((stats.killed, stats.children), (2, 2));
    assert_eq!((result.safety_checked, result.safety_rejected), (2, 0));
    let shapes: Vec<_> = result
        .final_population
        .iter()
        .map(|g| (g.topology.num_neurons, g.topology.num_layers))
        .collect();
    assert_eq!(shapes, [(16, 2), (16, 2), (24, 3), (24, 3)]);
    // Of six pairs, four differ in precisely the two duplicated coordinates.
    let distance = (8.0 / (40.0 + 1e-10) + 1.0 / (5.0 + 1e-10)) / 19.0;
    assert!((stats.diversity - 4.0 * distance / 6.0).abs() < 1e-15);
    assert!((stats.mean_fitness - 0.672_656_25).abs() < 1e-15);
}

#[test]
fn a_refusal_consumes_a_vacancy_without_creating_an_extra_lineage_record() {
    let result = evolve_run(&EvolveConfig {
        seed: 7,
        pop_size: 16,
        n_generations: 2,
        safety_bounds: SafetyBounds {
            max_neurons: 16,
            ..Default::default()
        },
        ..Default::default()
    });
    assert_eq!(result.safety_checked, 16);
    assert_eq!(result.safety_rejected, 1);
    assert_eq!(result.total_replications, 15);
    assert_eq!(result.final_population.len(), 15);
    assert_eq!(result.lineage.len(), 31);
    let last = &result.stats_per_generation[1];
    assert_eq!(
        (last.killed, last.children, last.safety_rejections),
        (8, 7, 1)
    );
    assert!(result
        .final_population
        .iter()
        .all(|g| g.topology.num_neurons <= 16));
}

#[test]
fn full_history_extinction_keeps_evaluations_and_records_empty_generations() {
    let result = evolve_run(&EvolveConfig {
        pop_size: 4,
        n_generations: 2,
        stagnation_gens: 0,
        extinction_kill_fraction: 1.0,
        ..Default::default()
    });
    assert_eq!(result.extinction_count, 2);
    assert_eq!(result.stats_per_generation.len(), 2);
    assert_eq!(result.stats_per_generation[0].killed, 4);
    assert_eq!(result.stats_per_generation[1].killed, 0);
    for (stats, extinctions) in result.stats_per_generation.iter().zip(1..) {
        assert_eq!((stats.population_size, stats.children), (0, 0));
        assert_eq!(stats.extinctions, extinctions);
        assert_eq!((stats.diversity, stats.mean_fitness), (0.0, 0.0));
    }
    assert_eq!(result.hall_of_fame.len(), 1); // four equal seeds
    assert!(result.final_population.is_empty());
    assert_eq!(result.safety_checked, 0);
    assert_eq!(result.lineage.len(), 4);
}

#[test]
fn a_single_parent_mutates_without_a_crossover_partner_outside_industrial_mode() {
    let result = evolve_run(&EvolveConfig {
        pop_size: 3,
        n_generations: 1,
        elitism: 0,
        industrial_mode: false,
        crossover_prob: 1.0,
        max_age: 0,
        ..Default::default()
    });
    assert_eq!(result.total_replications, 2);
    assert_eq!(result.lineage.len(), 5);
    for child in &result.lineage[3..] {
        assert_eq!(child.parent_id, result.lineage[0].genome_id);
        assert_eq!(child.generation, 1);
    }
}

#[test]
fn results_require_finite_numbers_even_when_the_input_was_finite() {
    let mut cfg = EvolveConfig {
        n_generations: 1,
        pop_size: 4,
        industrial_mode: false,
        ..EvolveConfig::default()
    };
    cfg.fitness.accuracy_bias = 1e308;
    cfg.fitness.accuracy_neuron_coef = 0.0;
    for (weight, field) in [(2.0, "best_fitness"), (1.0, "mean_fitness")] {
        cfg.fitness.w_accuracy = weight;
        let input = serde_json::to_string(&cfg).unwrap();
        let result = evolve_run(&serde_json::from_str(&input).unwrap());
        assert_eq!(
            serde_json::to_string(&result).unwrap_err().to_string(),
            format!("non-finite {field} at generation 1")
        );
    }

    cfg.fitness.accuracy_bias = 1e100;
    let result = evolve_run(&cfg);
    let json = serde_json::to_string(&result).unwrap();
    let restored: EvolveResult = serde_json::from_str(&json).unwrap();
    assert_eq!(restored.stats_per_generation[0].best_fitness, 1e100);
    assert_eq!(restored.stats_per_generation[0].mean_fitness, 1e100);
}

#[test]
fn selection_cannot_change_the_first_invalid_generation() {
    let mut cfg = EvolveConfig {
        n_generations: 4,
        pop_size: 4,
        industrial_mode: false,
        crossover_prob: 0.0,
        mutation: MutationConfig {
            point_rate: 0.05,
            structural_rate: 0.0,
            duplication_rate: 0.0,
            swap_rate: 0.0,
            ..Default::default()
        },
        ..Default::default()
    };
    cfg.fitness.accuracy_bias = 1e100;
    cfg.fitness.accuracy_neuron_coef = 0.0;
    cfg.fitness.w_accuracy = 1.0;
    cfg.fitness.w_energy = 0.0;
    cfg.fitness.w_latency = 0.0;
    for (seed, sigma, generation) in [(2, 1e308, 1), (43, 1e306, 1), (9, 1e308, 2)] {
        cfg.seed = seed;
        cfg.mutation.point_sigma = sigma;
        let snapshot = evolve_run(&cfg);
        assert_eq!(snapshot.stats_per_generation.len(), generation);
        assert_eq!(
            serde_json::to_string(&snapshot).unwrap_err().to_string(),
            format!("non-finite genome at generation {generation}")
        );
    }

    // With the same seed the overflowing mean precedes the faulty child.
    cfg.fitness.accuracy_bias = 1e308;
    let snapshot = evolve_run(&cfg);
    assert_eq!(snapshot.stats_per_generation.len(), 1);
    assert_eq!(
        serde_json::to_string(&snapshot).unwrap_err().to_string(),
        "non-finite mean_fitness at generation 1"
    );
}

#[test]
fn non_finite_values_in_a_saved_population_cannot_turn_into_null() {
    let mut result = evolve_run(&EvolveConfig {
        n_generations: 1,
        pop_size: 4,
        ..EvolveConfig::default()
    });
    result.stats_per_generation[0].diversity = f64::NAN;
    assert_eq!(
        serde_json::to_string(&result).unwrap_err().to_string(),
        "non-finite diversity at generation 1"
    );
    result.stats_per_generation[0].diversity = 0.0;
    result.lineage[0].fitness = f64::NEG_INFINITY;
    assert_eq!(
        serde_json::to_string(&result).unwrap_err().to_string(),
        "non-finite lineage.fitness at generation 0"
    );
    result.lineage[0].fitness = 0.0;
    result.hall_of_fame[0].identity_deep = f64::NAN;
    assert_eq!(
        serde_json::to_string(&result).unwrap_err().to_string(),
        "non-finite genome at generation 0"
    );
    result.hall_of_fame[0].identity_deep = 0.0;
    result.pareto_front[0].plasticity.stdp_lr = f64::INFINITY;
    assert_eq!(
        serde_json::to_string(&result).unwrap_err().to_string(),
        "non-finite genome at generation 0"
    );
}

#[test]
fn topology_counts_cannot_wrap_before_the_safety_check() {
    let mut vector = Genome::default().to_vector();
    for index in [0, 1, 4] {
        vector[index] = f64::MAX;
    }
    let parent = Genome::from_vector(&vector, 0);
    assert_eq!(parent.topology.num_neurons, i32::MAX);
    assert_eq!(parent.topology.num_layers, i32::MAX);
    assert_eq!(parent.topology.bitstream_length, i32::MAX);

    // The second draw of seed 2 selects a structural increment of two.
    let mut engine = MutationEngine::new(
        MutationConfig {
            structural_rate: 1.0,
            max_neurons: 1024,
            ..Default::default()
        },
        2,
    );
    let (child, _) = engine.mutate(&parent);
    assert_eq!(child.topology.num_neurons, 1024);
    assert_eq!(parent.topology.num_neurons, i32::MAX);
}

#[test]
fn a_genome_stands_once_among_the_best() {
    let organism = |id: &str, composite: f64, accuracy: f64, latency_score: f64| {
        let mut organism = Organism::new(Genome::default(), 0);
        organism.genome.genome_id = id.into();
        organism.fitness = Some(FitnessResult {
            composite,
            accuracy,
            latency_score,
            ..Default::default()
        });
        organism
    };
    let mut hall = HallOfFame::new(2);
    for (fitness, entered) in [(0.5, true), (0.4, false), (0.5, false), (0.7, true)] {
        assert_eq!(hall.update(&organism("a", fitness, 0.0, 0.0)), entered);
    }
    assert!(hall.update(&organism("b", 0.1, 0.0, 0.0)));
    assert!(!hall.update(&organism("c", 0.05, 0.0, 0.0)));
    let places: Vec<_> = hall
        .entries
        .iter()
        .map(|(fitness, genome)| (*fitness, genome.genome_id.as_str()))
        .collect();
    assert_eq!(places, [(0.7, "a"), (0.1, "b")]);

    let mut front = ParetoFront::default();
    let ids = |front: &ParetoFront| -> Vec<String> {
        front
            .front
            .iter()
            .map(|o| o.genome.genome_id.clone())
            .collect()
    };
    assert!(front.update(&organism("a", 0.0, 0.5, 0.0)));
    assert!(front.update(&organism("b", 0.0, 0.4, 0.9)));
    assert!(front.update(&organism("a", 0.0, 0.5, 0.0)));
    assert_eq!(ids(&front), ["b", "a"]);
    assert!(!front.update(&organism("a", 0.0, 0.3, 0.0)));
    assert_eq!(ids(&front), ["b"]);
}

#[test]
fn survivors_of_an_extinction_have_a_whole_window() {
    let mut detector = ExtinctionDetector::new(3, 0.9);
    let events: Vec<_> = (0..9).map(|_| detector.check(0.5)).collect();
    assert_eq!(
        events,
        [false, false, true, false, false, true, false, false, true]
    );
    assert_eq!(detector.extinction_count, 3);
}
