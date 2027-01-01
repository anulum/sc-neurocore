# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Evolutionary fitness contracts and evaluation

"""Evaluate software and FPGA fitness for evolutionary genomes."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, Optional

from sc_neurocore.evo_substrate.genome import Genome


class FitnessType(Enum):
    """Identify the objective exposed by a fitness evaluation."""

    ACCURACY = "accuracy"
    ENERGY = "energy"
    LATENCY = "latency"
    COMPOSITE = "composite"


@dataclass
class FitnessResult:
    """Fitness evaluation result."""

    genome_id: str
    accuracy: float = 0.0
    energy_score: float = 0.0
    latency_score: float = 0.0
    composite: float = 0.0

    def compute_composite(
        self, w_acc: float = 0.5, w_energy: float = 0.3, w_latency: float = 0.2
    ) -> float:
        """Update and return the weighted three-objective fitness.

        Parameters
        ----------
        w_acc : float, default=0.5
            Weight of the accuracy.
        w_energy : float, default=0.3
            Weight of the energy.
        w_latency : float, default=0.2
            Weight of the latency.

        Returns
        -------
        float
            The weighted sum, which is stored in ``composite`` too.
        """
        self.composite = (
            w_acc * self.accuracy + w_energy * self.energy_score + w_latency * self.latency_score
        )
        return self.composite


#: Weights of accuracy, energy and latency for each objective.
_WEIGHTS = {
    FitnessType.ACCURACY: (1.0, 0.0, 0.0),
    FitnessType.ENERGY: (0.0, 1.0, 0.0),
    FitnessType.LATENCY: (0.0, 0.0, 1.0),
    FitnessType.COMPOSITE: (0.5, 0.3, 0.2),
}


class FitnessEvaluator:
    """Evaluates organism fitness from simulation metrics.

    Parameters
    ----------
    fitness_type : FitnessType, default=FitnessType.COMPOSITE
        Objective that selection follows: one score alone, or all three weighted.
    """

    def __init__(self, fitness_type: FitnessType = FitnessType.COMPOSITE) -> None:
        self.fitness_type = fitness_type

    def evaluate(self, genome: Genome, metrics: Dict[str, float]) -> FitnessResult:
        """Evaluate one genome from simulation metrics and hardware proxies.

        Parameters
        ----------
        genome : Genome
            Genome whose topology determines energy and latency proxies.
        metrics : Dict[str, float]
            Simulation metrics; the optional accuracy key is in [0, 1].

        Returns
        -------
        FitnessResult
            The scores of the genome with their weighted sum.
        """
        result = FitnessResult(genome_id=genome.genome_id)
        result.accuracy = metrics.get("accuracy", 0.0)

        # Energy: fewer neurons + shorter bitstreams = better
        neuron_pen = min(genome.topology.num_neurons / 1024.0, 1.0)
        bs_pen = min(genome.topology.bitstream_length / 1024.0, 1.0)
        result.energy_score = max(0.0, 1.0 - 0.5 * neuron_pen - 0.5 * bs_pen)

        # Latency: fewer layers = faster
        result.latency_score = max(0.0, 1.0 - genome.topology.num_layers / 10.0)

        result.compute_composite(*_WEIGHTS[self.fitness_type])
        return result


@dataclass
class HWFitnessReport:
    """Fitness feedback from actual FPGA execution."""

    genome_id: str
    fpga_cycles: int = 0
    fpga_power_mw: float = 0.0
    fpga_accuracy: float = 0.0
    fmax_mhz: float = 0.0
    timing_met: bool = True

    @property
    def hw_composite(self) -> float:
        """Weighted accuracy, clock, and timing-closure score; a clock that was not measured scores 0."""
        time_score = min(1.0, 100.0 / max(1.0, self.fmax_mhz))
        return (
            0.5 * self.fpga_accuracy
            + 0.3 * (1.0 - time_score)
            + 0.2 * (1.0 if self.timing_met else 0.0)
        )


class HWFitnessCollector:
    """Collects HW fitness from deployed organisms."""

    def __init__(self) -> None:
        self.reports: Dict[str, HWFitnessReport] = {}

    def submit(self, report: HWFitnessReport) -> None:
        """Store the latest FPGA fitness report for one genome."""
        self.reports[report.genome_id] = report

    def get(self, genome_id: str) -> Optional[HWFitnessReport]:
        """Return the latest report for the genome, if submitted."""
        return self.reports.get(genome_id)

    @property
    def total_reports(self) -> int:
        """Return the number of genomes with submitted FPGA reports."""
        return len(self.reports)


__all__ = [
    "FitnessEvaluator",
    "FitnessResult",
    "FitnessType",
    "HWFitnessCollector",
    "HWFitnessReport",
]
