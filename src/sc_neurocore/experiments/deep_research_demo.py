# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Deep Research Demo

"""Six research components, one after another, each with a result to check.

A transformer block, a bitstream from a chaotic map, a neuron that computes XOR, a
random-walk solver of the heat equation, a memristive layer with faulty devices and a
graph layer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from sc_neurocore.chaos.rng import ChaoticRNG
from sc_neurocore.graphs.gnn import StochasticGraphLayer
from sc_neurocore.layers.memristive import MemristiveDenseLayer
from sc_neurocore.layers.vectorized_layer import VectorizedSCLayer
from sc_neurocore.neurons.dendritic import StochasticDendriticNeuron
from sc_neurocore.physics.heat import StochasticHeatSolver
from sc_neurocore.transformers.block import StochasticTransformerBlock

Array = NDArray[np.float64]


@dataclass(frozen=True)
class ResearchDemoResult:
    """Inputs and outputs of the six components.

    Attributes
    ----------
    token : Array
        Input of the transformer block.
    transformed : Array
        Its output.
    chaotic_bits : NDArray[np.uint8]
        Bits of the chaotic map for the probability 0.5.
    truth_table : dict[tuple[int, int], int]
        Output of the dendritic neuron for each pair of binary inputs.
    temperature : Array
        Density of the walkers in 20 cells of the bar.
    ideal_weights : Array
        Weights of the layer before the faults of the devices.
    faulty_weights : Array
        The same weights in the memristive layer.
    graph_features : Array
        New features of two connected nodes.
    """

    token: Array
    transformed: Array
    chaotic_bits: NDArray[np.uint8]
    truth_table: dict[tuple[int, int], int]
    temperature: Array
    ideal_weights: Array
    faulty_weights: Array
    graph_features: Array


def heat_profile(time: float = 10.0, walkers: int = 1000) -> Array:
    """Spread heat from the middle of a bar of length 20.

    Parameters
    ----------
    time : float, default=10.0
        Time after the heat was placed. The diffusivity is 0.1, so the profile is a
        normal distribution with the variance ``0.2 * time`` until it reaches an end.
    walkers : int, default=1000
        Random walkers.

    Returns
    -------
    Array
        Density in 20 cells of length 1.
    """
    heat = StochasticHeatSolver(length=20.0, num_walkers=walkers, diffusivity=0.1, dt=0.1)
    heat.set_initial_delta(10.0)
    heat.evolve_to(time)
    return heat.get_density(n_bins=20)


def faulty_layer(stuck_rate: float = 0.1, seed: int = 1) -> tuple[Array, Array]:
    """Map one layer onto a memristor crossbar with faults.

    Parameters
    ----------
    stuck_rate : float, default=0.1
        Share of the devices that hold 0 or 1 whatever was written.
    seed : int, default=1
        Seed of the weights. The faults come from the global generator of NumPy.

    Returns
    -------
    tuple[Array, Array]
        The weights that were meant, and those that the devices hold.
    """
    ideal = VectorizedSCLayer(n_inputs=10, n_neurons=5, seed=seed)
    faulty = MemristiveDenseLayer(n_inputs=10, n_neurons=5, seed=seed, stuck_rate=stuck_rate)
    return np.asarray(ideal.weights), np.asarray(faulty.weights)


def run_deep_research_demo() -> ResearchDemoResult:
    """Run the six components and print their results.

    Returns
    -------
    ResearchDemoResult
        What the lines show.
    """
    token = np.random.random(8)
    transformed = StochasticTransformerBlock(d_model=8, n_heads=1).forward(token)
    print(f"[1] Transformer block: {_short(token[:4])} -> {_short(transformed[:4])}")

    bits = ChaoticRNG(r=4.0).generate_bitstream(0.5, 20)
    print(f"[2] Chaotic bits: {bits}")

    neuron = StochasticDendriticNeuron()
    table = {(a, b): neuron.step(a, b) for a in (0, 1) for b in (0, 1)}
    print("[3] Dendritic XOR: " + ", ".join(f"{a},{b} -> {y}" for (a, b), y in table.items()))

    temperature = heat_profile()
    print(f"[4] Temperature in the middle of the bar: {_short(temperature[8:12])}")

    ideal, faulty = faulty_layer()
    change = float(np.abs(faulty - ideal).mean())
    print(f"[5] Mean change of a weight by faulty devices: {change:.3f}")

    layer = StochasticGraphLayer(np.array([[0, 1], [1, 0]]), n_features=4)
    features = np.asarray(layer.forward(np.eye(2, 4)))
    print(f"[6] Graph layer, features of node 0: {_short(features[0])}")
    return ResearchDemoResult(token, transformed, bits, table, temperature, ideal, faulty, features)


def _short(values: np.ndarray[Any, Any]) -> str:
    return "[" + " ".join(f"{value:.3f}" for value in values) + "]"


if __name__ == "__main__":
    run_deep_research_demo()
