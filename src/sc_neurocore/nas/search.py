# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Hardware-aware SNN NAS engine

"""Search for small networks that are accurate and cheap in energy.

The search is NSGA-II (K. Deb et al., IEEE Transactions on Evolutionary Computation 6, 182-197,
2002) over the widths of the layers, the lengths of their bitstreams, their neuron models and their
delays. The accuracy comes from a function of the caller, LUTs and energy from
:func:`sc_neurocore.energy.estimate`.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from sc_neurocore.energy.estimator import estimate
from sc_neurocore.energy.fpga_models import TARGETS

from ._ranking import best, ranked
from .search_space import Architecture, SearchSpace

AccuracyFn = Callable[[Architecture], float]

#: Draws for each new architecture that is wanted. A small space can hold no further one.
_DRAWS = 20


@dataclass
class NASResult:
    """What a search found.

    Attributes
    ----------
    pareto_front : list[Architecture]
        Architectures within the budget that no other one beats in both accuracy and energy, the
        most accurate first. Of several with the same two values it holds one.
    all_evaluated : list[Architecture]
        Every architecture that was evaluated, each once.
    generations : int
        Generations after the first, random one.
    total_evaluations : int
        Number of evaluated architectures.
    """

    pareto_front: list[Architecture]
    all_evaluated: list[Architecture]
    generations: int
    total_evaluations: int

    def best_accuracy(self) -> Architecture | None:
        """Return the most accurate architecture of the front, or None when the front is empty."""
        if not self.pareto_front:
            return None
        return max(self.pareto_front, key=lambda a: a.fitness_accuracy)

    def best_efficiency(self) -> Architecture | None:
        """Return the architecture with the least energy, or None when the front is empty."""
        if not self.pareto_front:
            return None
        return min(self.pareto_front, key=lambda a: a.fitness_energy_nj)

    def summary(self) -> str:
        """Return the numbers of the search and one line for each architecture of the front."""
        lines = [
            f"NAS Result: {self.generations} generations, {self.total_evaluations} evaluations",
            f"Pareto front: {len(self.pareto_front)} architectures",
        ]
        for i, a in enumerate(self.pareto_front):
            lines.append(
                f"  [{i}] {a.layer_widths} L={a.bitstream_lengths} "
                f"acc={a.fitness_accuracy:.3f} luts={a.fitness_luts} "
                f"E={a.fitness_energy_nj:.1f}nJ"
            )
        if self.all_evaluated and not self.pareto_front:
            smallest = min(self.all_evaluated, key=lambda a: a.fitness_luts)
            lines.append(
                f"  none fits into the budget; the smallest needs {smallest.fitness_luts} LUTs "
                f"and {smallest.fitness_multipliers} multipliers"
            )
        return "\n".join(lines)


def _evaluate(arch: Architecture, target: str, accuracy_fn: AccuracyFn | None) -> None:
    """Write the estimated cost and the accuracy into ``arch``."""
    mean_length = int(np.mean(arch.bitstream_lengths))
    report = estimate(arch.layer_sizes, target=target, bitstream_length=mean_length)
    arch.fitness_luts = report.total_luts
    arch.fitness_multipliers = report.total_multipliers
    arch.fitness_energy_nj = report.energy_per_inference_nj

    if accuracy_fn is None:
        # A stand-in for trying the search out: more weights and longer bitstreams count as better.
        weights = min(arch.total_params / 10000, 1.0)
        arch.fitness_accuracy = 0.5 * weights + 0.5 * min(mean_length / 256, 1.0)
        return
    arch.fitness_accuracy = float(accuracy_fn(arch))
    if not math.isfinite(arch.fitness_accuracy):
        raise ValueError(f"accuracy_fn returned {arch.fitness_accuracy} for {arch.layer_widths}")


def _points(
    archs: Sequence[Architecture], budget: tuple[int, int]
) -> tuple[list[tuple[float, ...]], list[int]]:
    """Return accuracy and energy, better the smaller, and what lies above the budget.

    The budget holds LUTs and multipliers; those above it are added up.
    """
    max_luts, max_multipliers = budget
    return (
        [(-arch.fitness_accuracy, arch.fitness_energy_nj) for arch in archs],
        [
            max(arch.fitness_luts - max_luts, 0)
            + max(arch.fitness_multipliers - max_multipliers, 0)
            for arch in archs
        ],
    )


def _ranked(population: Sequence[Architecture], budget: tuple[int, int]) -> list[Architecture]:
    """Return the population from best to worst."""
    return [population[i] for i in ranked(*_points(population, budget))]


def nas(
    space: SearchSpace,
    target: str = "ice40",
    population_size: int = 50,
    generations: int = 20,
    max_luts: int | None = None,
    accuracy_fn: AccuracyFn | None = None,
    seed: int = 42,
    max_multipliers: int | None = None,
) -> NASResult:
    """Search a space for the best trade-offs of accuracy and energy.

    Every architecture is evaluated once. An architecture over the budget can be a parent, because
    a smaller one may come from it, but it never stands in the front.

    Parameters
    ----------
    space : SearchSpace
        What may be combined.
    target : str, default="ice40"
        FPGA whose LUTs and energy are estimated: 'ice40', 'ecp5', 'artix7' or 'zynq'. The estimate
        counts every neuron as a LIF neuron and leaves delays out.
    population_size : int, default=50
        Architectures that survive a generation, and new ones in each.
    generations : int, default=20
        Generations after the first, random one.
    max_luts : int | None, default=None
        Budget of LUTs. None stands for all LUTs of the target.
    accuracy_fn : AccuracyFn | None, default=None
        Returns the accuracy of an architecture, a finite number and the higher the better. Without
        it a formula stands in that grows with the weights and the lengths and knows no task.
    seed : int, default=42
        Seed of the random numbers. The same seed gives the same result.
    max_multipliers : int | None, default=None
        Budget of hardware multipliers. None stands for all multipliers of the target.

    Returns
    -------
    NASResult
        The front and every evaluated architecture.

    Raises
    ------
    ValueError
        If the target is unknown, the population is empty, ``generations`` is negative or
        ``accuracy_fn`` returns no finite number.
    """
    if target not in TARGETS:
        problem = f"Unknown target '{target}'. Options: {list(TARGETS)}"
        raise ValueError(problem)
    if population_size < 1 or generations < 0:
        raise ValueError("population_size must be at least 1 and generations at least 0")
    budget = (
        TARGETS[target].total_luts if max_luts is None else max_luts,
        TARGETS[target].total_dsp if max_multipliers is None else max_multipliers,
    )
    rng = np.random.RandomState(seed)
    known: dict[object, Architecture] = {}

    def new(draw: Callable[[], Architecture]) -> list[Architecture]:
        """Draw architectures until a generation of unknown ones is evaluated."""
        found: list[Architecture] = []
        for _ in range(_DRAWS * population_size):
            arch = draw()
            if arch.genes not in known:
                _evaluate(arch, target, accuracy_fn)
                known[arch.genes] = arch
                found.append(arch)
                if len(found) == population_size:
                    break
        return found

    def parent() -> Architecture:
        """Return the better one of two members drawn at random."""
        return population[int(rng.randint(0, len(population), size=2).min())]

    def child() -> Architecture:
        """Return a mixture of two parents of the same depth, or a changed parent."""
        first, second = parent(), parent()
        if first.n_layers == second.n_layers and rng.random_sample() < 0.7:
            return space.crossover(first, second, rng)
        return space.mutate(first, rng)

    population = _ranked(new(lambda: space.random_architecture(rng)), budget)
    for _ in range(generations):
        population = _ranked(population + new(child), budget)[:population_size]

    evaluated = list(known.values())
    return NASResult(
        pareto_front=[evaluated[i] for i in best(*_points(evaluated, budget))],
        all_evaluated=evaluated,
        generations=generations,
        total_evaluations=len(evaluated),
    )
