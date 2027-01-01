# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Evolutionary replication workflow

"""Compose evaluation, selection, mutation, safety, and population renewal."""

from __future__ import annotations

from math import isfinite
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from sc_neurocore.evo_substrate.ecology import ExtinctionDetector
from sc_neurocore.evo_substrate.fitness import FitnessEvaluator
from sc_neurocore.evo_substrate.genome import Genome
from sc_neurocore.evo_substrate.lineage import LineageTracker
from sc_neurocore.evo_substrate.organism import Organism
from sc_neurocore.evo_substrate.safety import (
    FormalSafetyGuard,
    RuntimeFaultCheck,
    RuntimeFaultConfig,
)
from sc_neurocore.evo_substrate.selection import (
    AgeRegulator,
    BloatPenalizer,
    HallOfFame,
    ParetoFront,
    TournamentSelector,
)
from sc_neurocore.evo_substrate.speciation import population_diversity, shared_fitness
from sc_neurocore.evo_substrate.statistics import EvoStatisticsTracker, GenerationStats
from sc_neurocore.evo_substrate.variation import CrossoverEngine, MutationEngine
from sc_neurocore.fault_injection import (
    DegradationAction,
    DegradationPlan,
    GracefulDegradationPolicy,
)


class ReplicationEngine:
    """Manages organism reproduction, mutation, and deployment.

    Selection → Replication → Mutation → Safety Check → Deploy
    """

    def __init__(
        self,
        mutation_engine: Optional[MutationEngine] = None,
        crossover_engine: Optional[CrossoverEngine] = None,
        fitness_evaluator: Optional[FitnessEvaluator] = None,
        max_population: int = 32,
        elitism: int = 1,
        industrial_mode: bool = True,
        runtime_fault_config: Optional[RuntimeFaultConfig] = None,
        degradation_policy: Optional[GracefulDegradationPolicy] = None,
    ) -> None:
        self.mutator = mutation_engine or MutationEngine()
        self.crossover = crossover_engine or CrossoverEngine()
        self.evaluator = fitness_evaluator or FitnessEvaluator()
        self.max_population = max_population
        self.elitism = elitism
        self.population: List[Organism] = []
        self.graveyard: List[Organism] = []
        self.generation: int = 0
        self.total_replications: int = 0
        self.lineage = LineageTracker()
        self.runtime_fault_config = runtime_fault_config
        self.degradation_policy = degradation_policy or GracefulDegradationPolicy()

        # Industrial Features
        self.industrial_mode = industrial_mode
        self.tournament = TournamentSelector()
        self.safety_guard = FormalSafetyGuard()
        self.age_regulator = AgeRegulator(max_age=20)
        self.bloat_penalizer = BloatPenalizer()
        self.extinction_detector = ExtinctionDetector(stagnation_gens=10, kill_fraction=0.9)
        self.hall_of_fame = HallOfFame()
        self.pareto_front = ParetoFront()
        self.stats_tracker = EvoStatisticsTracker()

    def seed(self, genome: Genome) -> Organism:
        """Seed the population with an initial organism."""
        genome.compute_id()
        org = Organism(genome=genome, birth_generation=0)
        self.population.append(org)
        self.lineage.record(org, "seed")
        return org

    def replicate(self, parent: Organism) -> Optional[Organism]:
        """Mutate a parent and record the child if it passes the safety check.

        Parameters
        ----------
        parent : Organism
            Source of the new genome.

        Returns
        -------
        Optional[Organism]
            The child, or None when the configured safety limits reject it.

        Raises
        ------
        RuntimeError
            A gene remains non-finite after mutation and the safety check.
        """
        # A large draw can exceed the floating-point range. Topology sizes
        # saturate during reconstruction. Check the remaining genes below.
        with np.errstate(over="ignore"):
            child_genome, mut_type = self.mutator.mutate(parent.genome)
        return self._accept_child(child_genome, mut_type.value)

    def replicate_crossover(self, parent_a: Organism, parent_b: Organism) -> Optional[Organism]:
        """Cross two genomes and record the child if it passes the safety check.

        Parameters
        ----------
        parent_a : Organism
            First source of genes.
        parent_b : Organism
            Second source of genes.

        Returns
        -------
        Optional[Organism]
            The child, or None when the configured safety limits reject it.

        Raises
        ------
        RuntimeError
            A gene remains non-finite after crossover and the safety check.
        """
        child_genome = self.crossover.crossover(parent_a.genome, parent_b.genome)
        return self._accept_child(child_genome, "crossover")

    def _accept_child(self, genome: Genome, operation: str) -> Optional[Organism]:
        """Validate a candidate before counting a birth or writing lineage.

        Parameters
        ----------
        genome : Genome
            Newly created candidate.
        operation : str
            Origin to record in the lineage.

        Returns
        -------
        Optional[Organism]
            The child, or None for a rejected candidate.

        Raises
        ------
        RuntimeError
            A gene in the accepted topology is non-finite.
        """
        if self.industrial_mode and not self.safety_guard.check(genome).passed:
            return None
        if not np.isfinite(genome.to_vector()).all():
            raise RuntimeError(
                f"non-finite genome at generation {self.generation or genome.generation}"
            )

        child = Organism(genome=genome, birth_generation=self.generation)
        self.total_replications += 1
        self.lineage.record(child, operation)
        if len(self.population) < self.max_population:
            self.population.append(child)
        return child

    def evaluate_all(self, metrics_fn: Callable[[Genome], Dict[str, float]]) -> None:
        """Evaluate fitness for all living organisms."""
        for org in self.population:
            if org.alive:
                metrics = metrics_fn(org.genome)
                org.fitness = self.evaluator.evaluate(org.genome, metrics)
                org.lifespan_steps += 1

                if self.industrial_mode:
                    org.fitness.composite = self.bloat_penalizer.penalize(
                        org.fitness.composite, org.genome
                    )
                    # A distance with an infinite gene is NaN in both the
                    # native and NumPy paths. Check the survivors below.
                    with np.errstate(invalid="ignore"):
                        org.fitness.composite = shared_fitness(org, self.population)
                    if self.runtime_fault_config is not None:
                        self.verify_runtime_faults(org, self.runtime_fault_config)
                    self.hall_of_fame.update(org)
                    self.pareto_front.update(org)

    def verify_runtime_faults(
        self,
        organism: Organism,
        config: Optional[RuntimeFaultConfig] = None,
    ) -> RuntimeFaultCheck:
        """Run seeded runtime fault diagnosis and apply bounded degradation."""
        cfg = config or self.runtime_fault_config or RuntimeFaultConfig()
        streams = self._runtime_bitstreams(organism.genome, cfg)
        replay_seed = int(organism.genome.weight_seed + cfg.seed_offset)
        plan = self.degradation_policy.evaluate(
            streams,
            layer_id=organism.genome.genome_id or "unidentified",
            fault_model=cfg.fault_model,
            ber=cfg.ber,
            seed=replay_seed,
        )
        check = RuntimeFaultCheck.from_plan(organism, plan)
        organism.runtime_fault_checks.append(check)
        self._apply_runtime_fault_plan(organism, plan, cfg)
        return check

    def _runtime_bitstreams(
        self, genome: Genome, config: RuntimeFaultConfig
    ) -> np.ndarray[Any, Any]:
        neurons = max(1, min(config.sample_neurons, genome.topology.num_neurons))
        length = max(1, genome.topology.bitstream_length)
        rng = np.random.default_rng(int(genome.weight_seed + config.seed_offset))
        return (rng.random((neurons, length)) < 0.5).astype(np.uint8)

    def _apply_runtime_fault_plan(
        self,
        organism: Organism,
        plan: DegradationPlan,
        config: RuntimeFaultConfig,
    ) -> None:
        if plan.action == DegradationAction.NOMINAL:
            return
        organism.genome.topology.bitstream_length = plan.recommended_bitstream_length
        organism.genome.compute_id()
        if organism.fitness is None:
            return
        if plan.action == DegradationAction.REPLAY_WITH_SEED:
            organism.fitness.composite *= config.fitness_penalty_on_replay
        else:
            organism.fitness.composite *= config.fitness_penalty_on_extend

    def select_and_cull(self, survival_fraction: float = 0.5) -> int:
        """Count each member lost to age, extinction or fitness selection once.

        Parameters
        ----------
        survival_fraction : float, default=0.5
            Fraction of evaluated survivors to retain, subject to elitism.

        Returns
        -------
        int
            Number of living members moved to the graveyard in this call.
        """
        cohort = [org for org in self.population if org.alive]
        if self.industrial_mode:
            self.age_regulator.apply(cohort, self.generation)
            if self.extinction_detector.check(self.best_fitness):
                self.extinction_detector.apply(cohort, self.mutator.rng)

        alive = [o for o in cohort if o.alive and o.fitness is not None]
        alive.sort(
            key=lambda o: o.fitness.composite if o.fitness is not None else float("-inf"),
            reverse=True,
        )

        cutoff = max(self.elitism + 1, int(len(alive) * survival_fraction))
        for org in alive[cutoff:]:
            org.alive = False

        self.population = [org for org in cohort if org.alive]
        self.graveyard.extend(org for org in cohort if not org.alive)
        return len(cohort) - len(self.population)

    def evolve_generation(self, metrics_fn: Callable[[Genome], Dict[str, float]]) -> Dict[str, Any]:
        """Run a generation and report its survivors and their offspring.

        Parameters
        ----------
        metrics_fn : Callable[[Genome], Dict[str, float]]
            Return the measurements used to score a living genome.

        Returns
        -------
        Dict[str, Any]
            Counts, fitness and diversity after selection and replication.

        Raises
        ------
        RuntimeError
            An accepted gene or reported statistic is non-finite. The generation is not recorded.
        """
        self.generation += 1

        # 1. Evaluate
        self.evaluate_all(metrics_fn)

        # 2. Select + cull
        killed = self.select_and_cull()

        # 3. Replicate from survivors
        survivors = list(self.population)
        children_created = 0
        bounds = self.safety_guard.bounds
        births = bounds.max_replications_per_gen if self.industrial_mode else len(survivors)

        for i in range(len(survivors)):
            if len(self.population) >= self.max_population or children_created >= births:
                break

            parent: Optional[Organism]
            partner: Optional[Organism]
            if self.industrial_mode:
                parent = self.tournament.select(survivors, self.mutator.rng)
                partner = self.tournament.select(survivors, self.mutator.rng)
            else:
                parent = survivors[i]
                partner = survivors[(i + 1) % len(survivors)] if len(survivors) > 1 else None

            # Named invariant (owner ruling 2026-12-30)
            # The loop runs only for survivors. Both selectors return one of them.
            if parent is None:  # pragma: no cover - named invariant
                continue

            child_added: Optional[Organism] = None
            if partner and self.mutator.rng.random() < 0.3:
                child_added = self.replicate_crossover(parent, partner)
            else:
                child_added = self.replicate(parent)

            if child_added:
                children_created += 1

        best = self.best_fitness
        mean = self.mean_fitness
        with np.errstate(invalid="ignore"):
            diversity = self._finite_stat("diversity", population_diversity(self.population))
        stats = GenerationStats(
            generation=self.generation,
            population_size=len(self.population),
            best_fitness=best,
            mean_fitness=mean,
            diversity=diversity,
            extinctions=self.extinction_detector.extinction_count if self.industrial_mode else 0,
        )
        if self.industrial_mode:
            self.stats_tracker.record(stats)

        return {
            "generation": self.generation,
            "population_size": len(self.population),
            "killed": killed,
            "children": children_created,
            "best_fitness": stats.best_fitness,
            "mean_fitness": stats.mean_fitness,
            "diversity": stats.diversity,
            "extinctions": stats.extinctions,
        }

    def _finite_stat(self, field: str, value: float) -> float:
        """Check a numeric field before publishing it in a generation report.

        Parameters
        ----------
        field : str
            Name of the statistic in the result.
        value : float
            Score or distance computed for this generation.

        Returns
        -------
        float
            The unmodified finite statistic.

        Raises
        ------
        RuntimeError
            The calculation produced an infinity or a NaN.
        """
        if not isfinite(value):
            raise RuntimeError(f"non-finite {field} at generation {self.generation}")
        return value

    @property
    def best_organism(self) -> Optional[Organism]:
        """Return the highest-fitness living organism, if one is evaluated."""
        alive_with_fitness = [o for o in self.population if o.alive and o.fitness]
        return (
            max(
                alive_with_fitness,
                key=lambda o: o.fitness.composite if o.fitness is not None else float("-inf"),
            )
            if alive_with_fitness
            else None
        )

    @property
    def best_fitness(self) -> float:
        """Return the best living composite fitness, or zero when unavailable."""
        b = self.best_organism
        return self._finite_stat("best_fitness", b.fitness.composite if b and b.fitness else 0.0)

    @property
    def mean_fitness(self) -> float:
        """Return mean composite fitness across evaluated organisms."""
        fits = [o.fitness.composite for o in self.population if o.fitness]
        # Treat an overflowing reduction like any other non-finite result,
        # independently of the caller's NumPy warning settings.
        with np.errstate(over="ignore", invalid="ignore"):
            return self._finite_stat("mean_fitness", float(np.mean(fits)) if fits else 0.0)


__all__ = ["ReplicationEngine"]
