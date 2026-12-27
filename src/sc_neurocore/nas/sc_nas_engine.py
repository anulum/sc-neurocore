# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Hardware-Aware SC-NAS Engine (Evolutionary)

"""Search layer widths, neuron models, bitstream lengths and decorrelators under an FPGA budget.

The search is evolutionary and orders its candidates as NSGA-II does. Accuracy and resources come
from formulas, not from a simulation or a synthesis: the accuracy falls with the variance of the
bitstreams, the resources grow with neurons and lengths by assumed factors. A candidate names its
layers only; it has no inputs and no weights. An optimiser can estimate the accuracy instead.
"""

from __future__ import annotations

import copy
import hashlib
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

import numpy as np

from ._ranking import best, crowding_distance, ranked

#: Draws for each new candidate that is wanted.
_DRAWS = 20


class DecorrelationStrategy(Enum):
    """Supported bitstream decorrelation generators for SC-NAS candidates."""

    LFSR = "lfsr"
    SOBOL = "sobol"
    HALTON = "halton"
    HYBRID = "hybrid"


class NeuronType(Enum):
    """Neuron model families available to the hardware-aware NAS search."""

    LIF = "LIF"
    IZHIKEVICH = "Izhikevich"
    ADEX = "AdEx"
    HH = "Hodgkin-Huxley"


# Neuron-type hardware complexity multipliers (vs LIF baseline)
NEURON_LUT_MULTIPLIER: Dict[NeuronType, float] = {
    NeuronType.LIF: 1.0,
    NeuronType.IZHIKEVICH: 1.8,
    NeuronType.ADEX: 2.2,
    NeuronType.HH: 4.5,
}
NEURON_DSP_COST: Dict[NeuronType, int] = {
    NeuronType.LIF: 0,
    NeuronType.IZHIKEVICH: 1,
    NeuronType.ADEX: 2,
    NeuronType.HH: 4,
}


@dataclass
class FPGAResourceBudget:
    """Hardware resource constraints for the target FPGA."""

    max_luts: int = 500_000
    max_ffs: int = 500_000
    max_bram_kb: int = 2048
    max_dsp: int = 256
    max_power_mw: float = 5000.0

    def utilisation(self, luts: int, ffs: int, bram: int, dsp: int) -> Dict[str, float]:
        """Return per-resource utilisation ratios for a candidate design."""
        return {
            "luts": luts / self.max_luts,
            "ffs": ffs / self.max_ffs,
            "bram": bram / self.max_bram_kb,
            "dsp": dsp / self.max_dsp,
        }


@dataclass
class NASObjective:
    """What a candidate must keep to.

    Attributes
    ----------
    min_accuracy : float, default=0.90
        Least accuracy of a candidate of the front.
    min_bitstream_length : int, default=64
        Shortest bitstream of a layer that the search draws or changes.
    max_bitstream_length : int, default=4096
        Longest one.
    allowed_neuron_types : List[NeuronType], default=field(default_factory=lambda: list(NeuronType))
        Neuron models to choose from.
    allowed_decorrelators : List[DecorrelationStrategy], default=field(default_factory=lambda: list(DecorrelationStrategy))
        Decorrelators to choose from.
    """

    min_accuracy: float = 0.90
    min_bitstream_length: int = 64
    max_bitstream_length: int = 4096
    allowed_neuron_types: List[NeuronType] = field(default_factory=lambda: list(NeuronType))
    allowed_decorrelators: List[DecorrelationStrategy] = field(
        default_factory=lambda: list(DecorrelationStrategy)
    )


@dataclass
class LayerConfig:
    """Configuration for a single network layer."""

    neurons: int
    neuron_type: NeuronType
    bitstream_length: int
    decorrelation: DecorrelationStrategy

    @property
    def lut_cost(self) -> int:
        """Return estimated LUT cost for this layer."""
        base = self.neurons * 12
        length_factor = int(math.log2(max(64, self.bitstream_length))) * 5
        type_mult = NEURON_LUT_MULTIPLIER.get(self.neuron_type, 1.0)
        return int((base + length_factor * self.neurons) * type_mult)

    @property
    def ff_cost(self) -> int:
        """Return estimated flip-flop cost for this layer."""
        return self.neurons * (self.bitstream_length // 64 + 8)

    @property
    def dsp_cost(self) -> int:
        """Return estimated DSP block cost for this layer."""
        per_neuron = NEURON_DSP_COST.get(self.neuron_type, 0)
        return self.neurons * per_neuron

    @property
    def bram_cost_kb(self) -> float:
        """Return estimated BRAM storage cost in kibibytes."""
        # Weight storage: neurons × bitstream_length bits → KB
        return (self.neurons * self.bitstream_length) / 8192.0

    @property
    def power_cost(self) -> float:
        """Return estimated dynamic power cost in milliwatts."""
        type_mult = NEURON_LUT_MULTIPLIER.get(self.neuron_type, 1.0)
        return self.neurons * 0.01 * (self.bitstream_length / 256.0) * type_mult


@dataclass
class SCCandidate:
    """Layers that a search considers, with their estimated accuracy and resources.

    Attributes
    ----------
    layers : List[LayerConfig]
        The layers from the first to the last.
    fitness : float, default=0.0
        Accuracy, less 0.5 when a limit of the search is broken.
    accuracy : float, default=0.0
        Estimated accuracy.
    total_luts : int, default=0
        LUTs of all layers.
    total_ffs : int, default=0
        Flip-flops of all layers.
    total_dsp : int, default=0
        DSP blocks of all layers.
    total_bram_kb : float, default=0.0
        Block RAM of all layers in kibibytes.
    total_power_mw : float, default=0.0
        Dynamic power of all layers in milliwatts.
    generation : int, default=0
        Generation in which the candidate was drawn.
    crowding_distance : float, default=0.0
        Distance of its neighbours in a front, written by :func:`pareto_front`.
    excess : float, default=0.0
        How far it breaks the limits of the search that evaluated it, 0 when it keeps them.
    """

    layers: List[LayerConfig]
    fitness: float = 0.0
    accuracy: float = 0.0
    total_luts: int = 0
    total_ffs: int = 0
    total_dsp: int = 0
    total_bram_kb: float = 0.0
    total_power_mw: float = 0.0
    generation: int = 0
    crowding_distance: float = 0.0
    excess: float = 0.0

    def evaluate_resources(self) -> None:
        """Update aggregate resource estimates from the candidate layers."""
        self.total_luts = sum(l.lut_cost for l in self.layers)
        self.total_ffs = sum(l.ff_cost for l in self.layers)
        self.total_dsp = sum(l.dsp_cost for l in self.layers)
        self.total_bram_kb = sum(l.bram_cost_kb for l in self.layers)
        self.total_power_mw = sum(l.power_cost for l in self.layers)

    def meets_budget(self, budget: FPGAResourceBudget) -> bool:
        """Return whether this candidate fits within an FPGA resource budget."""
        self.evaluate_resources()
        return (
            self.total_luts <= budget.max_luts
            and self.total_ffs <= budget.max_ffs
            and self.total_dsp <= budget.max_dsp
            and self.total_bram_kb <= budget.max_bram_kb
            and self.total_power_mw <= budget.max_power_mw
        )

    @property
    def fingerprint(self) -> str:
        """Return a deterministic non-cryptographic architecture fingerprint."""
        desc = "|".join(
            f"{l.neurons}-{l.neuron_type.value}-{l.bitstream_length}-{l.decorrelation.value}"
            for l in self.layers
        )
        # MD5 used for de-duplication of architecture descriptors —
        # NOT a security boundary. `usedforsecurity=False` tells
        # bandit/B324 + FIPS-140 that this is a non-cryptographic use.
        return hashlib.md5(desc.encode(), usedforsecurity=False).hexdigest()[:12]


# ── Fitness Evaluator ────────────────────────────────────────────────


class SCFitnessEvaluator:
    """Estimate an accuracy from the variance of the bitstreams.

    A bitstream of length N that encodes the probability p has the variance p (1 - p) / N. The
    estimate is 1 less ten times the mean variance of the layers, after a factor for the
    decorrelator: 1.0 for LFSR, 0.8 for Halton, 0.7 for Sobol and 0.6 for the mixture. The ten and
    the factors are assumptions; no task and no measurement stands behind them.
    """

    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)

    def evaluate(self, candidate: SCCandidate, target_p: float = 0.5) -> float:
        """Write the estimate for the encoded probability ``target_p`` into the candidate and return it."""
        variances = []
        for layer in candidate.layers:
            p = target_p
            var = p * (1 - p) / layer.bitstream_length
            decorr_bonus = {
                DecorrelationStrategy.LFSR: 1.0,
                DecorrelationStrategy.SOBOL: 0.7,
                DecorrelationStrategy.HALTON: 0.8,
                DecorrelationStrategy.HYBRID: 0.6,
            }[layer.decorrelation]
            variances.append(var * decorr_bonus)
        mean_var = float(np.mean(variances)) if variances else 0.5
        accuracy = max(0.0, min(1.0, 1.0 - mean_var * 10.0))
        candidate.accuracy = accuracy
        return accuracy


# ── Pareto Front ─────────────────────────────────────────────────────


#: Values of a candidate that are better the larger they are; of the others less is better.
_MORE_IS_BETTER = frozenset({"accuracy", "fitness"})


def pareto_front(
    candidates: List[SCCandidate],
    objectives: Sequence[str] = ("accuracy", "total_luts", "total_power_mw"),
) -> List[SCCandidate]:
    """Return the candidates that no other one beats, and write their crowding distances.

    One beats another when it is as good in every objective and better in one. Limits of a search
    are not looked at.

    Parameters
    ----------
    candidates : List[SCCandidate]
        Evaluated candidates.
    objectives : Sequence[str], default=("accuracy", "total_luts", "total_power_mw")
        Names of the compared values of :class:`SCCandidate`. More is better of ``accuracy`` and
        ``fitness``, less of every other one.

    Returns
    -------
    List[SCCandidate]
        The front, sorted by the first objective, the best first. Of several candidates with the
        same values it holds the first.
    """
    points = _points(candidates, objectives)
    front = best(points, [0.0] * len(points))
    for i, distance in zip(front, crowding_distance([points[i] for i in front]), strict=True):
        candidates[i].crowding_distance = distance
    return [candidates[i] for i in front]


def _points(
    candidates: Sequence[SCCandidate],
    objectives: Sequence[str] = ("accuracy", "total_luts", "total_power_mw"),
) -> list[tuple[float, ...]]:
    """Return the objectives of each candidate as values that are better the smaller they are."""
    return [
        tuple(
            -getattr(c, name) if name in _MORE_IS_BETTER else getattr(c, name)
            for name in objectives
        )
        for c in candidates
    ]


# ── Evolutionary NAS ─────────────────────────────────────────────────


#: Lengths that a new layer can get, as far as the objective allows them.
_LENGTHS = (64, 128, 256, 512, 1024, 2048, 4096)


class EvolutionaryNAS:
    """Evolutionary search with the selection of NSGA-II over accuracy, LUTs and power.

    Parameters
    ----------
    objective : NASObjective
        Least accuracy, and what a layer may be built from.
    budget : FPGAResourceBudget
        Resources that a candidate may use.
    population_size : int, default=50
        Candidates that survive a generation, and new ones in each.
    num_generations : int, default=100
        Most generations after the first, random one.
    mutation_rate : float, default=0.3
        Share of the new candidates that come from one changed parent; the others mix two.
    seed : int, default=42
        Seed of the random numbers. The same seed gives the same result.
    convergence_patience : int, default=0
        End after this many generations without a better fitness, or 0 to go through all.
    surrogate_optimizer : Any | None, default=None
        Optimiser that chooses lengths and decorrelators and estimates the accuracy in place of the
        formula. The resources still come from the formulas. A
        :class:`~sc_neurocore.optimizer.surrogate_sc_optimizer.SurrogateSCOptimizer` needs
        ``decorrelators=("LFSR", "Sobol", "Halton")`` and ``modes=("SC", "Hybrid")``.

    Raises
    ------
    ValueError
        If the population is empty or the number of generations is negative.
    """

    def __init__(
        self,
        objective: NASObjective,
        budget: FPGAResourceBudget,
        population_size: int = 50,
        num_generations: int = 100,
        mutation_rate: float = 0.3,
        seed: int = 42,
        convergence_patience: int = 0,
        surrogate_optimizer: Any | None = None,
    ):
        if population_size < 1 or num_generations < 0:
            raise ValueError("population_size must be at least 1 and num_generations at least 0")
        self.objective = objective
        self.budget = budget
        self.pop_size = population_size
        self.num_generations = num_generations
        self.mutation_rate = mutation_rate
        self.convergence_patience = convergence_patience
        self.rng = np.random.default_rng(seed)
        self.evaluator = SCFitnessEvaluator(seed)
        self.surrogate_optimizer = surrogate_optimizer
        self.history: List[Dict[str, Any]] = []
        self._known: set[str] = set()
        shortest, longest = objective.min_bitstream_length, objective.max_bitstream_length
        self._lengths = [n for n in _LENGTHS if shortest <= n <= longest] or [shortest]

    def _random_layer(self) -> LayerConfig:
        neuron_types = self.objective.allowed_neuron_types
        decorrelators = self.objective.allowed_decorrelators
        return LayerConfig(
            neurons=int(self.rng.choice([16, 32, 64, 128, 256])),
            neuron_type=neuron_types[int(self.rng.integers(0, len(neuron_types)))],
            bitstream_length=int(self.rng.choice(self._lengths)),
            decorrelation=decorrelators[int(self.rng.integers(0, len(decorrelators)))],
        )

    def _random_candidate(self, gen: int = 0) -> SCCandidate:
        n_layers = int(self.rng.integers(2, 6))
        layers = [self._random_layer() for _ in range(n_layers)]
        c = SCCandidate(layers=layers, generation=gen)
        c.evaluate_resources()
        return c

    def _mutate(self, candidate: SCCandidate, gen: int) -> SCCandidate:
        c = SCCandidate(
            layers=[copy.deepcopy(l) for l in candidate.layers],
            generation=gen,
        )
        action = self.rng.choice(["length", "neuron", "decorr", "add", "remove", "neuron_count"])

        if action == "length" and c.layers:
            idx = int(self.rng.integers(0, len(c.layers)))
            factor = self.rng.choice([0.5, 2.0])
            new_len = int(c.layers[idx].bitstream_length * factor)
            c.layers[idx].bitstream_length = max(
                self.objective.min_bitstream_length,
                min(self.objective.max_bitstream_length, new_len),
            )
        elif action == "neuron" and c.layers:
            idx = int(self.rng.integers(0, len(c.layers)))
            neuron_types = self.objective.allowed_neuron_types
            c.layers[idx].neuron_type = neuron_types[int(self.rng.integers(0, len(neuron_types)))]
        elif action == "decorr" and c.layers:
            idx = int(self.rng.integers(0, len(c.layers)))
            decorrelators = self.objective.allowed_decorrelators
            c.layers[idx].decorrelation = decorrelators[
                int(self.rng.integers(0, len(decorrelators)))
            ]
        elif action == "add":
            c.layers.append(self._random_layer())
        elif action == "remove" and len(c.layers) > 2:
            idx = int(self.rng.integers(0, len(c.layers)))
            c.layers.pop(idx)
        elif action == "neuron_count" and c.layers:
            idx = int(self.rng.integers(0, len(c.layers)))
            factor = self.rng.choice([0.5, 2.0])
            c.layers[idx].neurons = max(4, min(512, int(c.layers[idx].neurons * factor)))

        c.evaluate_resources()
        return c

    def _crossover(self, a: SCCandidate, b: SCCandidate, gen: int) -> SCCandidate:
        min_len = min(len(a.layers), len(b.layers))
        layers = []
        for i in range(min_len):
            layers.append(copy.deepcopy(a.layers[i] if self.rng.random() < 0.5 else b.layers[i]))
        c = SCCandidate(layers=layers, generation=gen)
        c.evaluate_resources()
        return c

    def _evaluate_candidate(self, candidate: SCCandidate) -> SCCandidate:
        """Return the candidate with its accuracy, its excess and its fitness."""
        refused = False
        if self.surrogate_optimizer is not None:
            from sc_neurocore.nas.surrogate_bridge import evaluate_candidate_with_surrogate

            evaluation = evaluate_candidate_with_surrogate(candidate, self.surrogate_optimizer)
            candidate, refused = evaluation.candidate, not evaluation.report.feasible
        else:
            self.evaluator.evaluate(candidate)

        limits = self.budget
        uses = [
            (candidate.total_luts, limits.max_luts),
            (candidate.total_ffs, limits.max_ffs),
            (candidate.total_dsp, limits.max_dsp),
            (candidate.total_bram_kb, limits.max_bram_kb),
            (candidate.total_power_mw, limits.max_power_mw),
        ]
        candidate.excess = (
            sum(max(used - limit, 0) / max(limit, 1) for used, limit in uses)
            + max(self.objective.min_accuracy - candidate.accuracy, 0.0)
            + refused
        )
        candidate.fitness = candidate.accuracy - (0.5 if candidate.excess else 0.0)
        return candidate

    def _new(self, draw: Callable[[], SCCandidate]) -> List[SCCandidate]:
        """Draw candidates until a generation of unknown ones is evaluated."""
        found: List[SCCandidate] = []
        for _ in range(_DRAWS * self.pop_size):
            candidate = draw()
            if candidate.fingerprint not in self._known:
                self._known.add(candidate.fingerprint)
                found.append(self._evaluate_candidate(candidate))
                if len(found) == self.pop_size:
                    break
        return found

    def _ranked(self, population: List[SCCandidate]) -> List[SCCandidate]:
        """Return the population from best to worst."""
        order = ranked(_points(population), [c.excess for c in population])
        return [population[i] for i in order]

    def _child(self, population: List[SCCandidate], gen: int) -> SCCandidate:
        """Return a changed parent or a mixture of two; each parent is the best of three drawn."""

        def parent() -> SCCandidate:
            """Return the best of three members drawn at random."""
            return population[int(self.rng.integers(0, len(population), size=3).min())]

        if self.rng.random() < self.mutation_rate:
            return self._mutate(parent(), gen)
        return self._crossover(parent(), parent(), gen)

    def search(self) -> List[SCCandidate]:
        """Run the search. A second call begins anew and goes on with the random numbers.

        Returns
        -------
        List[SCCandidate]
            Of all evaluated candidates within the limits those that no other one beats, the most
            accurate first. The list is empty when nothing keeps the limits.
        """
        self.history = []
        self._known = set()
        population = self._ranked(self._new(lambda: self._random_candidate(0)))
        evaluated = list(population)
        stale_count = 0
        prev_best = -1.0

        for gen in range(1, self.num_generations + 1):
            offspring = self._new(lambda: self._child(population, gen))
            evaluated += offspring
            population = self._ranked(population + offspring)[: self.pop_size]

            top = max(population, key=lambda c: c.fitness)
            self.history.append(
                {
                    "generation": gen,
                    "best_fitness": top.fitness,
                    "best_accuracy": top.accuracy,
                    "best_luts": top.total_luts,
                    "best_dsp": top.total_dsp,
                    "best_bram_kb": top.total_bram_kb,
                    "best_power": top.total_power_mw,
                    "pop_size": len(population),
                }
            )

            # Convergence detection
            if self.convergence_patience > 0:
                if abs(top.fitness - prev_best) < 1e-8:
                    stale_count += 1
                else:
                    stale_count = 0
                prev_best = top.fitness
                if stale_count >= self.convergence_patience:
                    break

        return pareto_front([c for c in evaluated if not c.excess])


# ── NAS Report ───────────────────────────────────────────────────────


@dataclass
class NASReport:
    """Summary report from an SC-NAS search."""

    pareto_front: List[SCCandidate]
    search_history: List[Dict[str, Any]]
    wall_time_s: float = 0.0

    @property
    def best_accuracy(self) -> float:
        """Return the best accuracy in the Pareto front, or zero when empty."""
        if not self.pareto_front:
            return 0.0
        return max(c.accuracy for c in self.pareto_front)

    @property
    def most_efficient(self) -> Optional[SCCandidate]:
        """Return the lowest-LUT candidate in the Pareto front, if present."""
        if not self.pareto_front:
            return None
        return min(self.pareto_front, key=lambda c: c.total_luts)

    def summary(self) -> str:
        """Return a deterministic human-readable search summary."""
        lines = [
            "SC-NAS Report",
            f"  Pareto front size: {len(self.pareto_front)}",
            f"  Best accuracy: {self.best_accuracy:.4f}",
            f"  Search time: {self.wall_time_s:.2f}s",
        ]
        if self.most_efficient:
            e = self.most_efficient
            lines.append(f"  Most efficient: {e.total_luts} LUTs, {e.accuracy:.4f} acc")
        return "\n".join(lines)


def run_nas(
    objective: Optional[NASObjective] = None,
    budget: Optional[FPGAResourceBudget] = None,
    population_size: int = 50,
    num_generations: int = 100,
    seed: int = 42,
    convergence_patience: int = 0,
    surrogate_optimizer: Any | None = None,
) -> NASReport:
    """Run the search of :class:`EvolutionaryNAS` and time it.

    Parameters
    ----------
    objective : Optional[NASObjective], default=None
        Least accuracy, and what a layer may be built from. None stands for the defaults.
    budget : Optional[FPGAResourceBudget], default=None
        Resources that a candidate may use. None stands for the defaults.
    population_size : int, default=50
        Candidates that survive a generation, and new ones in each.
    num_generations : int, default=100
        Most generations after the first, random one.
    seed : int, default=42
        Seed of the random numbers. The same seed gives the same front.
    convergence_patience : int, default=0
        End after this many generations without a better fitness, or 0 to go through all.
    surrogate_optimizer : Any | None, default=None
        Optimiser that chooses lengths and decorrelators and estimates the accuracy.

    Returns
    -------
    NASReport
        The front, the best candidate of each generation and the time.
    """
    obj = objective or NASObjective()
    bgt = budget or FPGAResourceBudget()
    engine = EvolutionaryNAS(
        obj,
        bgt,
        population_size,
        num_generations,
        seed=seed,
        convergence_patience=convergence_patience,
        surrogate_optimizer=surrogate_optimizer,
    )
    t0 = time.perf_counter()
    front = engine.search()
    elapsed = time.perf_counter() - t0
    return NASReport(
        pareto_front=front,
        search_history=engine.history,
        wall_time_s=elapsed,
    )


# ── Verilog Emitter ─────────────────────────────────────────────────


class NASVerilogEmitter:
    """Emits SystemVerilog for Pareto-optimal SC-NAS candidates."""

    @staticmethod
    def emit(candidate: SCCandidate, module_name: str = "sc_nas_network") -> str:
        """Generate SystemVerilog for a searched architecture."""
        lines = [
            "// SC-NeuroCore — SC-NAS Auto-Generated Architecture",
            f"// Fingerprint: {candidate.fingerprint}",
            f"// Accuracy: {candidate.accuracy:.4f}",
            f"// Resources: {candidate.total_luts} LUTs, {candidate.total_dsp} DSPs, "
            f"{candidate.total_bram_kb:.1f} KB BRAM, {candidate.total_power_mw:.2f} mW",
            "",
            f"module {module_name} #(",
        ]

        params = []
        for i, layer in enumerate(candidate.layers):
            params.append(f"    parameter L{i}_NEURONS    = {layer.neurons},")
            params.append(f"    parameter L{i}_BITSTREAM  = {layer.bitstream_length},")
            params.append(f'    parameter L{i}_DECORR     = "{layer.decorrelation.value}",')
        if params:
            params[-1] = params[-1].rstrip(",")
        lines.extend(params)

        lines.append(")(")
        lines.append("    input  logic clk,")
        lines.append("    input  logic rst_n,")

        n_in = candidate.layers[0].neurons if candidate.layers else 16
        n_out = candidate.layers[-1].neurons if candidate.layers else 16
        bs_in = candidate.layers[0].bitstream_length if candidate.layers else 256
        bs_out = candidate.layers[-1].bitstream_length if candidate.layers else 256
        lines.append(f"    input  logic [{bs_in - 1}:0] sc_input  [0:{n_in - 1}],")
        lines.append(f"    output logic [{bs_out - 1}:0] sc_output [0:{n_out - 1}],")
        lines.append(f"    output logic [{n_out - 1}:0] spike_out")
        lines.append(");")
        lines.append("")

        # Instantiate layers
        for i, layer in enumerate(candidate.layers):
            neuron_module = {
                NeuronType.LIF: "sc_lif_neuron",
                NeuronType.IZHIKEVICH: "sc_izhikevich_neuron",
                NeuronType.ADEX: "sc_adex_neuron",
                NeuronType.HH: "sc_hh_neuron",
            }.get(layer.neuron_type, "sc_lif_neuron")

            lines.append(
                f"    // Layer {i}: {layer.neurons} × {neuron_module} "
                f"(N={layer.bitstream_length}, {layer.decorrelation.value})"
            )
            lines.append(f"    genvar g{i};")
            lines.append("    generate")
            lines.append(
                f"        for (g{i} = 0; g{i} < L{i}_NEURONS; g{i} = g{i} + 1) begin : layer{i}_gen"
            )
            lines.append(f"            {neuron_module} #(")
            lines.append(f"                .BITSTREAM_W(L{i}_BITSTREAM)")
            lines.append(f"            ) u_l{i} (")
            lines.append("                .clk(clk),")
            lines.append("                .rst_n(rst_n)")
            lines.append("            );")
            lines.append("        end")
            lines.append("    endgenerate")
            lines.append("")

        lines.append("endmodule")
        return "\n".join(lines)

    @staticmethod
    def emit_pareto(front: List[SCCandidate]) -> Dict[str, str]:
        """Emit Verilog for all Pareto-optimal candidates."""
        result = {}
        for i, c in enumerate(front):
            name = f"sc_nas_pareto_{i}"
            result[name] = NASVerilogEmitter.emit(c, module_name=name)
        return result
