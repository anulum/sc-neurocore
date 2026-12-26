# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Neuromorphic Swarm Control Demo

"""Evolve the weights of a swarm and compare the best swarm with a random one.

All agents of a swarm share one weight vector. The genetic algorithm scores every vector
once, in an arena of its own, so most of a score is luck, and a few generations do not
reliably beat a random vector. The comparison at the end shows this: both vectors run in
the same arenas, which the evolution has not seen.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from sc_neurocore.swarm import (
    AgentConfig,
    EnvConfig,
    EvolverConfig,
    SwarmEnvironment,
    SwarmEvolver,
    SwarmFitness,
)

AGENTS = AgentConfig(n_sensory=20, n_hidden=16, n_motor=2, seed=42)


@dataclass(frozen=True)
class SwarmDemoResult:
    """Scores of the evolution and of the comparison.

    Attributes
    ----------
    history : list[float]
        Best score of every generation, each from an arena of its own.
    random : float
        Mean score of a random weight vector over the arenas of the comparison.
    evolved : float
        Mean score of the evolved vector over the same arenas.
    """

    history: list[float]
    random: float
    evolved: float


def mean_fitness(weights: NDArray[np.float64], steps: int, arenas: int = 8) -> float:
    """Score a weight vector in several arenas.

    Parameters
    ----------
    weights : NDArray[np.float64]
        Weights that all ten agents share.
    steps : int
        Steps of each run.
    arenas : int, default=8
        Number of arenas. Their seeds are always the same.

    Returns
    -------
    float
        Mean of the composite scores.
    """
    scores = []
    for arena in range(arenas):
        swarm = SwarmEnvironment(EnvConfig(n_agents=10, agent_config=AGENTS, seed=1000 + arena))
        for agent in swarm.agents:
            agent.weights = weights
        for _ in range(steps):
            swarm.step()
        scores.append(SwarmFitness.composite(swarm))
    return float(np.mean(scores))


def run_demo(generations: int = 6, population: int = 12, steps: int = 40) -> SwarmDemoResult:
    """Evolve a swarm and print the scores.

    Parameters
    ----------
    generations : int, default=6
        Generations to evaluate.
    population : int, default=12
        Weight vectors in each generation. The best quarter survives.
    steps : int, default=40
        Steps of each run.

    Returns
    -------
    SwarmDemoResult
        What the lines show.
    """
    evolver = SwarmEvolver(
        EvolverConfig(
            pop_size=population,
            n_elite=max(1, population // 4),
            mutation_rate=0.15,
            mutation_std=0.3,
            n_eval_steps=steps,
            agent_config=AGENTS,
            env_config=EnvConfig(n_agents=10),
            seed=123,
        )
    )
    start = evolver.population[0].copy()
    print(f"{population} vectors of {evolver.n_weights} weights, {steps} steps each")
    for generation in range(1, generations + 1):
        print(f"Generation {generation}: best score {evolver.evolve_generation():.3f}")

    result = SwarmDemoResult(
        history=list(evolver.best_fitness_history),
        random=mean_fitness(start, steps),
        evolved=mean_fitness(evolver.get_best_weights(), steps),
    )
    print(f"In the same arenas: random {result.random:.3f}, evolved {result.evolved:.3f}")
    return result


if __name__ == "__main__":
    run_demo()
