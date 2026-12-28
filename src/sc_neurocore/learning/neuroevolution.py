# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Genetic Algorithm for evolving SNN weights/parameters

"""Genetic algorithm for evolving spiking-neural-network weights and parameters."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from ..utils.model_bridge import layer_weights, store_layer_weights

logger = logging.getLogger(__name__)


def _weight_range(layer: Any) -> tuple[float, float]:
    """Return the smallest and the largest weight that the layer can hold."""
    if getattr(layer, "sc_mode", "unipolar") == "bipolar":
        return -1.0, 1.0
    return getattr(layer, "w_min", 0.0), getattr(layer, "w_max", 1.0)


def _mixed_connections(first: Any, second: Any) -> Any:
    """Take each place of two sparse matrices from one of them, a missing connection too."""
    width = first.shape[1]
    parts = [matrix.tocoo() for matrix in (first, second)]
    places = [part.row.astype(np.int64) * width + part.col for part in parts]
    union = np.union1d(*places)
    from_first = np.random.rand(union.size) > 0.5
    kept = [
        from_first[np.searchsorted(union, places[0])],
        ~from_first[np.searchsorted(union, places[1])],
    ]
    values = np.concatenate([part.data[keep] for part, keep in zip(parts, kept, strict=True)])
    chosen = np.concatenate([place[keep] for place, keep in zip(places, kept, strict=True)])
    return type(first)((values, np.divmod(chosen, width)), shape=first.shape)


@dataclass
class SNNGeneticEvolver:
    """Genetic algorithm for evolving SNN weights and parameters.

    Children mix the weights of two parents and mutate. A layer without weights has
    nothing to mix: the elite stays, and every other place gets a new layer from the
    factory, so that the search is a random one that keeps its best.
    """

    population_size: int = 20
    mutation_rate: float = 0.05
    elite_fraction: float = 0.2

    def __init__(self, layer_factory: Callable[[], Any], fitness_func: Callable[[Any], float]):
        self.layer_factory = layer_factory
        self.fitness_func = fitness_func
        # Initialize population
        self.population = [layer_factory() for _ in range(self.population_size)]

    def evolve(self, generations: int) -> Any:
        """Run the genetic algorithm.

        Parameters
        ----------
        generations : int
            How often the population is evaluated and renewed, at least once.

        Returns
        -------
        Any
            The best layer of the last evaluation. It stays in the population.

        Raises
        ------
        ValueError
            If ``generations`` is below one.
        """
        if generations < 1:
            raise ValueError(f"generations must be >= 1, got {generations}")
        for gen in range(generations):
            # 1. Evaluate Fitness
            scores = [self.fitness_func(ind) for ind in self.population]

            # Sort by fitness (descending)
            ranked_indices = np.argsort(scores)[::-1]
            ranked_pop = [self.population[i] for i in ranked_indices]

            logger.info("Gen %d: Best Fitness = %.4f", gen, scores[ranked_indices[0]])

            # 2. Selection (Elitism)
            n_elite = max(1, int(self.population_size * self.elite_fraction))
            next_gen = ranked_pop[:n_elite]

            # 3. Crossover & Mutation
            while len(next_gen) < self.population_size:
                # Simple random selection for parents
                p1, p2 = np.random.choice(ranked_pop[: n_elite + 5], 2, replace=False)
                child = self._crossover(p1, p2)
                self._mutate(child)
                next_gen.append(child)

            self.population = next_gen

        return self.population[0]  # Return best

    def _crossover(self, p1: Any, p2: Any) -> Any:
        # Create new instance
        child = self.layer_factory()
        first, second = layer_weights(p1), layer_weights(p2)
        if first is None:
            return child

        # Uniform crossover
        if hasattr(first, "tocoo"):
            mixed = _mixed_connections(first, second)
        else:
            mixed = np.where(np.random.rand(*first.shape) > 0.5, first, second)
        store_layer_weights(child, mixed)
        return child

    def _mutate(self, ind: Any) -> None:
        weights = layer_weights(ind)
        if weights is None:
            return

        # Gaussian mutation of the weights; a sparse matrix keeps its connections.
        mutated = weights.copy()
        values = mutated.data if hasattr(weights, "tocoo") else mutated
        mutation_mask = np.random.rand(*values.shape) < self.mutation_rate
        noise = np.random.normal(0, 0.1, values.shape)
        np.clip(values + noise * mutation_mask, *_weight_range(ind), out=values)
        store_layer_weights(ind, mutated)
