# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Exascale Demo

"""Four building blocks for large systems, run in one process.

A workload split over the ranks of MPI, a genetic search for the weights of a layer, the
exchange with an emulated hardware twin and names for active neurons.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from sc_neurocore.accel.mpi_driver import MPIDriver
from sc_neurocore.analysis.explainability import SpikeToConceptMapper
from sc_neurocore.drivers.physical_twin import PhysicalTwinBridge
from sc_neurocore.layers.vectorized_layer import VectorizedSCLayer
from sc_neurocore.learning.neuroevolution import SNNGeneticEvolver


@dataclass(frozen=True)
class ExascaleDemoResult:
    """Results of the four building blocks.

    Attributes
    ----------
    chunk : NDArray[np.int64]
        Part of ten items that this rank received.
    evolved : float
        Output of the evolved layer; the target is 1.
    twin_voltage : float
        Voltage that the emulated twin returned for 0.5.
    explanation : str
        Sentence with the names of the active neurons.
    """

    chunk: NDArray[np.int64]
    evolved: float
    twin_voltage: float
    explanation: str


def evolved_output(generations: int = 20, target: float = 1.0) -> float:
    """Evolve five weights until their sum, computed from streams, is near a target.

    Parameters
    ----------
    generations : int, default=20
        Generations of 20 layers.
    target : float, default=1.0
        Output for five inputs of 1, between 0 and 5.

    Returns
    -------
    float
        Output of the best layer.
    """

    def output(layer: VectorizedSCLayer) -> float:
        return float(layer.forward(np.ones(5))[0])

    best = SNNGeneticEvolver(
        lambda: VectorizedSCLayer(n_inputs=5, n_neurons=1),
        lambda layer: -abs(output(layer) - target),
    ).evolve(generations)
    return output(best)


def run_exascale_demo() -> ExascaleDemoResult:
    """Run the four building blocks and print their results.

    Returns
    -------
    ExascaleDemoResult
        What the lines show.
    """
    driver = MPIDriver()
    chunk = driver.scatter_workload(np.arange(10))
    print(f"[1] Rank {driver.rank} of {driver.size} received {len(chunk)} of 10 items")

    evolved = evolved_output()
    print(f"[2] Output of the evolved layer: {evolved:.3f} (target 1.0)")

    twin_voltage = PhysicalTwinBridge(mode="EMULATION").sync_step(0.5, 1)
    print(f"[3] Voltage of the emulated twin: {twin_voltage:.4f} (sent 0.5)")

    mapper = SpikeToConceptMapper({0: "Apple", 1: "Banana", 2: "Cherry"})
    explanation = mapper.explain(np.array([1, 0, 1]))
    print(f"[4] {explanation}")
    return ExascaleDemoResult(chunk, evolved, twin_voltage, explanation)


if __name__ == "__main__":
    run_exascale_demo()
