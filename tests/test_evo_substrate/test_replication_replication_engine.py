# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestReplicationEngine from former test_replication.py

"""Focused suite: TestReplicationEngine from former test_replication.py."""

from __future__ import annotations

import numpy as np
import pytest
import sc_neurocore.evo_substrate.evo_substrate as evo_mod
from sc_neurocore.evo_substrate.ecology import (
    ExtinctionDetector,
)
from sc_neurocore.evo_substrate.fitness import (
    FitnessResult,
)
from sc_neurocore.evo_substrate.genome import (
    Genome,
)
from sc_neurocore.evo_substrate.organism import (
    Organism,
)
from sc_neurocore.evo_substrate.replication import (
    ReplicationEngine,
)
from sc_neurocore.evo_substrate.safety import (
    FormalSafetyGuard,
    SafetyBounds,
)
from sc_neurocore.evo_substrate.selection import AgeRegulator
from sc_neurocore.evo_substrate.variation import MutationConfig, MutationEngine


class TestReplicationEngine:
    """The replication and selection engine."""

    def _metrics_fn(self, genome: Genome) -> dict[str, float]:
        return {"accuracy": 0.5 + 0.01 * genome.topology.num_neurons}

    def test_seed(self) -> None:
        """Seeding adds one organism with a genome id."""
        re = ReplicationEngine()
        g = Genome()
        org = re.seed(g)
        assert len(re.population) == 1
        assert org.genome.genome_id != ""

    def test_replicate(self) -> None:
        """A child records its parent and is counted."""
        re = ReplicationEngine()
        parent = re.seed(Genome())
        child = re.replicate(parent)
        assert child is not None
        assert child.genome.parent_id == parent.genome.genome_id
        assert re.total_replications == 1

    def test_non_industrial_replicate_bypasses_formal_safety(self) -> None:
        """Outside industrial mode the safety guard is not consulted."""
        re = ReplicationEngine(industrial_mode=False)
        re.safety_guard = FormalSafetyGuard(SafetyBounds(max_neurons=4))
        parent = re.seed(Genome())

        child = re.replicate(parent)

        assert child is not None
        assert re.safety_guard.checked == 0

    def test_replication_never_exceeds_population_capacity(self) -> None:
        """Replication never grows past the population capacity."""
        mutation_engine = ReplicationEngine(max_population=1)
        mutation_parent = mutation_engine.seed(Genome())
        mutation_child = mutation_engine.replicate(mutation_parent)

        crossover_engine = ReplicationEngine(max_population=2)
        first_parent = crossover_engine.seed(Genome())
        second_parent = crossover_engine.seed(Genome())
        crossover_child = crossover_engine.replicate_crossover(first_parent, second_parent)

        assert mutation_child is not None
        assert len(mutation_engine.population) == 1
        assert crossover_child is not None
        assert len(crossover_engine.population) == 2

    def test_evaluate_all(self) -> None:
        """Evaluation gives every organism a fitness."""
        re = ReplicationEngine()
        re.seed(Genome())
        re.evaluate_all(self._metrics_fn)
        assert re.population[0].fitness is not None

    def test_evaluate_all_ignores_dead_organisms(self) -> None:
        """Dead organisms are not evaluated."""
        re = ReplicationEngine()
        organism = re.seed(Genome())
        organism.alive = False

        re.evaluate_all(self._metrics_fn)

        assert organism.fitness is None
        assert re.hall_of_fame.size == 0

    def test_select_and_cull(self) -> None:
        """Culled organisms go to the graveyard."""
        re = ReplicationEngine(max_population=20)
        for i in range(10):
            g = Genome()
            g.topology.num_neurons = i + 5
            re.seed(g)
        re.evaluate_all(self._metrics_fn)
        killed = re.select_and_cull(survival_fraction=0.5)
        assert killed > 0
        assert len(re.graveyard) == killed

    def test_evolve_generation(self) -> None:
        """A generation reports its number, size and best fitness."""
        re = ReplicationEngine(max_population=8)
        for _ in range(4):
            re.seed(Genome())
        result = re.evolve_generation(self._metrics_fn)
        assert result["generation"] == 1
        assert result["population_size"] > 0
        assert result["best_fitness"] > 0

    def test_invalid_score_is_not_published(self) -> None:
        """An unusable best score stops the run before it enters the history."""
        engine = ReplicationEngine()
        engine.seed(Genome())
        with pytest.raises(RuntimeError, match="non-finite best_fitness at generation 1"):
            engine.evolve_generation(lambda genome: {"accuracy": float("inf")})
        assert not engine.stats_tracker.history

    def test_a_finite_score_can_overflow_the_mean(self) -> None:
        """Four survivors each score 5e307, too large to sum in a double."""
        engine = ReplicationEngine(industrial_mode=False, max_population=8)
        for _ in range(8):
            engine.seed(Genome())
        with (
            np.errstate(over="raise"),
            pytest.raises(RuntimeError, match="non-finite mean_fitness at generation 1"),
        ):
            engine.evolve_generation(lambda genome: {"accuracy": 1e308})
        assert engine.best_fitness == 5e307
        assert engine.generation == 1

    @pytest.mark.parametrize("industrial", [False, True])
    @pytest.mark.parametrize("gene", [float("nan"), float("inf"), float("-inf")])
    def test_diversity_must_also_be_finite(self, gene: float, industrial: bool) -> None:
        """Invalid distances identify the generation even under strict NumPy settings."""
        engine = ReplicationEngine(industrial_mode=industrial, max_population=2)
        engine.seed(Genome())
        other = Genome()
        other.neuron.tau_deep = gene
        engine.seed(other)
        with (
            np.errstate(invalid="raise"),
            pytest.raises(RuntimeError, match="non-finite diversity at generation 1"),
        ):
            engine.evolve_generation(lambda genome: {"accuracy": 0.5})
        assert not engine.stats_tracker.history

    def test_failed_mutation_does_not_create_a_birth_or_an_ancestry_record(self) -> None:
        """A continuous gene may overflow even if the child's topology fits."""
        config = MutationConfig(
            point_rate=0.05,
            point_sigma=1e306,
            structural_rate=0.0,
            duplication_rate=0.0,
            swap_rate=0.0,
        )
        engine = ReplicationEngine(
            mutation_engine=MutationEngine(config, rng_seed=1), max_population=2
        )
        parent = engine.seed(Genome())
        with (
            np.errstate(over="raise", invalid="raise"),
            pytest.raises(RuntimeError, match="non-finite genome at generation 1"),
        ):
            engine.evolve_generation(self._metrics_fn)
        assert engine.population == [parent]
        assert engine.total_replications == 0
        assert len(engine.lineage.records) == 1
        assert not engine.stats_tracker.history

    def test_extreme_topology_sizes_are_rejected_before_a_birth(self) -> None:
        """One seed overflows a count, another produces too many layers."""
        config = MutationConfig(
            point_rate=0.05,
            point_sigma=1e306,
            structural_rate=0.0,
            duplication_rate=0.0,
            swap_rate=0.0,
        )
        for seed in (27, 28):
            engine = ReplicationEngine(
                mutation_engine=MutationEngine(config, rng_seed=seed), max_population=2
            )
            parent = engine.seed(Genome())
            with np.errstate(over="raise", invalid="raise"):
                result = engine.evolve_generation(self._metrics_fn)
            assert result["children"] == 0
            assert engine.population == [parent]
            assert engine.safety_guard.checked == engine.safety_guard.rejected == 1
            assert len(engine.lineage.records) == 1

    def test_best_organism(self) -> None:
        """The engine reports its best organism."""
        re = ReplicationEngine()
        re.seed(Genome())
        re.evaluate_all(self._metrics_fn)
        assert re.best_organism is not None

    def test_mean_fitness(self) -> None:
        """The engine reports a positive mean fitness."""
        re = ReplicationEngine()
        for _ in range(4):
            re.seed(Genome())
        re.evaluate_all(self._metrics_fn)
        assert re.mean_fitness > 0

    def test_industrial_replicate_rejects_child_outside_safety_bounds(self) -> None:
        """In industrial mode an unsafe child is rejected."""
        re = ReplicationEngine()
        re.safety_guard = FormalSafetyGuard(SafetyBounds(max_neurons=4))
        parent_genome = Genome()
        parent_genome.topology.num_neurons = 16
        parent = re.seed(parent_genome)

        child = re.replicate(parent)

        assert child is None
        assert re.total_replications == 0
        assert re.safety_guard.rejected == 1

    def test_replicate_crossover_records_child_lineage_when_safety_passes(self) -> None:
        """A safe crossover child records both parents."""
        re = ReplicationEngine(max_population=4)
        parent_a = re.seed(Genome())
        parent_b_genome = Genome()
        parent_b_genome.topology.num_neurons = 24
        parent_b = re.seed(parent_b_genome)

        child = re.replicate_crossover(parent_a, parent_b)

        assert child is not None
        assert child.genome.parent_id == (
            f"{parent_a.genome.genome_id}x{parent_b.genome.genome_id}"
        )
        assert re.total_replications == 1
        assert len(re.population) == 3

    def test_industrial_replicate_crossover_rejects_child_outside_safety_bounds(self) -> None:
        """In industrial mode an unsafe crossover child is rejected."""
        re = ReplicationEngine()
        re.safety_guard = FormalSafetyGuard(SafetyBounds(max_neurons=4))
        parent_a = re.seed(Genome())
        parent_b = re.seed(Genome())

        child = re.replicate_crossover(parent_a, parent_b)

        assert child is None
        assert re.total_replications == 0
        assert re.safety_guard.rejected == 1

    def test_runtime_fault_replay_plan_applies_replay_penalty(self) -> None:
        """A fault replay plan sets the composite fitness to 0.5."""
        genome = Genome()
        genome.topology.bitstream_length = 64
        original = genome.compute_id()
        org = Organism(genome=genome, fitness=FitnessResult(original, composite=1.0))
        config = evo_mod.RuntimeFaultConfig(ber=1.0, seed_offset=5, fitness_penalty_on_replay=0.5)
        re = ReplicationEngine(runtime_fault_config=config)

        check = re.verify_runtime_faults(org)

        assert check.organism_id == original
        assert check.replay_seed == genome.weight_seed + 5
        assert check.affected_ratio == 1.0
        assert check.recommended_bitstream_length == 256
        assert org.genome.topology.bitstream_length == 256
        assert org.genome.genome_id != original
        assert org.fitness is not None
        assert org.fitness.composite == pytest.approx(0.5)
        assert check.action == evo_mod.DegradationAction.REPLAY_WITH_SEED.value
        assert org.runtime_fault_checks == [check]

    def test_industrial_select_and_cull_applies_extinction_event(self) -> None:
        """In industrial mode stagnation triggers an extinction event."""
        re = ReplicationEngine(max_population=8)
        re.extinction_detector = ExtinctionDetector(stagnation_gens=1, kill_fraction=0.5)
        for _ in range(4):
            org = re.seed(Genome())
            org.fitness = FitnessResult(org.genome.genome_id, composite=0.5)

        killed = re.select_and_cull(survival_fraction=1.0)

        assert killed == 2
        assert len(re.population) == 2
        assert len(re.graveyard) == 2
        assert all(not member.alive for member in re.graveyard)
        assert all(member.alive for member in re.population)
        assert re.extinction_detector.extinction_count == 1

    def test_non_industrial_generation_crosses_survivors_when_roll_is_low(self) -> None:
        """A low roll breeds a crossover child."""
        re = ReplicationEngine(
            max_population=3, industrial_mode=False, mutation_engine=MutationEngine(rng_seed=3)
        )
        first = re.seed(Genome())
        second_genome = Genome()
        second_genome.topology.num_neurons = 32
        second = re.seed(second_genome)
        first.fitness = FitnessResult(first.genome.genome_id, composite=0.9)
        second.fitness = FitnessResult(second.genome.genome_id, composite=0.8)

        result = re.evolve_generation(lambda genome: {"accuracy": 0.7})

        assert result["children"] == 1
        assert re.population[-1].genome.parent_id == (
            f"{first.genome.genome_id}x{second.genome.genome_id}"
        )

    @pytest.mark.parametrize(
        ("industrial", "seed", "crossover"), [(False, 3, False), (True, 42, False), (True, 3, True)]
    )
    def test_a_single_survivor_supplies_every_parent(
        self, industrial: bool, seed: int, crossover: bool
    ) -> None:
        """A lone survivor supplies the parent and both sides of any crossover."""
        engine = ReplicationEngine(
            max_population=2,
            industrial_mode=industrial,
            mutation_engine=MutationEngine(rng_seed=seed),
        )
        survivor = engine.seed(Genome())
        parent_id = survivor.genome.genome_id

        result = engine.evolve_generation(self._metrics_fn)

        assert (result["killed"], result["children"], result["population_size"]) == (0, 1, 2)
        parent, child = engine.population
        assert parent is survivor
        assert child is not survivor
        assert child.genome.parent_id == (f"{parent_id}x{parent_id}" if crossover else parent_id)

    def test_industrial_generation_continues_when_no_parent_survives(self) -> None:
        """A generation without survivors cannot select a parent or create a child."""
        engine = ReplicationEngine(max_population=4)
        engine.age_regulator = AgeRegulator(max_age=0)
        engine.extinction_detector = ExtinctionDetector(stagnation_gens=1, kill_fraction=1.0)
        parents = [engine.seed(Genome()) for _ in range(4)]

        first = engine.evolve_generation(self._metrics_fn)
        second = engine.evolve_generation(self._metrics_fn)

        assert first["killed"] == 4
        assert first["extinctions"] == 1
        assert second["killed"] == 0
        for generation in (first, second):
            assert generation["children"] == 0
            assert generation["population_size"] == 0
            assert generation["diversity"] == 0.0
        assert {id(member) for member in engine.graveyard} == {id(parent) for parent in parents}
        assert len(engine.graveyard) == 4
        assert not any(parent.alive for parent in parents)
        assert engine.lineage.num_records == 4

    @pytest.mark.parametrize("industrial", [False, True])
    def test_selected_parents_belong_to_the_surviving_population(self, industrial: bool) -> None:
        """Both selection modes use a survivor whenever a tournament can run."""
        engine = ReplicationEngine(max_population=4, industrial_mode=industrial)
        for size in (12, 16, 20, 24):
            genome = Genome()
            genome.topology.num_neurons = size
            engine.seed(genome)
        result = engine.evolve_generation(self._metrics_fn)

        assert (result["killed"], result["children"], result["population_size"]) == (2, 2, 4)
        surviving = {member.genome.genome_id for member in engine.population[:2]}
        assert len(surviving) == 2
        if industrial:
            for seed in (0, 7, 42):
                selected = engine.tournament.select(
                    engine.population[:2], np.random.default_rng(seed)
                )
                assert any(selected is member for member in engine.population[:2])
        for child in engine.population[2:]:
            assert set(child.genome.parent_id.split("x")) <= surviving

    def test_age_and_rank_remove_each_organism_only_once(self) -> None:
        """One old parent retires before selection removes two younger parents."""
        engine = ReplicationEngine(max_population=5)
        engine.age_regulator = AgeRegulator(max_age=1)
        elder = engine.seed(Genome())
        engine.evolve_generation(self._metrics_fn)
        for _ in range(3):
            engine.replicate(elder)
        assert len(engine.population) == 5
        before = {id(member) for member in engine.population}
        result = engine.evolve_generation(self._metrics_fn)
        lost = {id(member) for member in engine.graveyard}
        assert id(elder) in lost
        assert len(lost) == len(engine.graveyard) == result["killed"] == 3
        assert lost == before - {id(member) for member in engine.population}
        assert result["population_size"] == len(before) - len(lost) + result["children"]

    def test_generation_counts_no_child_when_formal_safety_rejects(self) -> None:
        """A rejected child is not counted."""
        re = ReplicationEngine(max_population=3)
        re.safety_guard = FormalSafetyGuard(SafetyBounds(max_neurons=4))
        re.seed(Genome())
        re.seed(Genome())

        result = re.evolve_generation(lambda genome: {"accuracy": 0.7})

        assert result["children"] == 0
        assert re.safety_guard.rejected > 0

    @pytest.mark.parametrize(("industrial", "births"), [(True, 2), (False, 5)])
    def test_births_of_a_generation_are_limited_in_industrial_mode(
        self, industrial: bool, births: int
    ) -> None:
        """Five survivors have two offspring when the bounds allow two."""
        engine = ReplicationEngine(max_population=20, elitism=4, industrial_mode=industrial)
        engine.safety_guard = FormalSafetyGuard(SafetyBounds(max_replications_per_gen=2))
        for neurons in range(16, 26):
            genome = Genome()
            genome.topology.num_neurons = neurons
            engine.seed(genome)
        result = engine.evolve_generation(self._metrics_fn)
        assert result["killed"] == 5
        assert result["children"] == engine.total_replications == births

    def test_lifespan_counts_the_evaluations_of_an_organism(self) -> None:
        """Every organism is evaluated in the generations after its birth."""
        engine = ReplicationEngine(max_population=4, industrial_mode=False)
        engine.seed(Genome())
        for _ in range(3):
            engine.evolve_generation(self._metrics_fn)
        ages = {
            organism.birth_generation: organism.lifespan_steps for organism in engine.population
        }
        assert len(ages) > 1
        assert all(steps == 3 - birth for birth, steps in ages.items())
