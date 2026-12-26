# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Quantum Neuromorphic Demo

"""Six components around a spiking network, one after another.

An Ising solver, an event camera, the majority vote of a federation, a small-world
connectome, a neuron with a homeostatic threshold and a digit classifier. The solver is
inspired by quantum annealing; nothing here runs on or simulates a quantum computer.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from sc_neurocore.interfaces.dvs_input import DVSInputLayer
from sc_neurocore.learning.federated import FederatedAggregator
from sc_neurocore.models.zoo import SCDigitClassifier
from sc_neurocore.neurons.homeostatic_lif import HomeostaticLIFNeuron
from sc_neurocore.solvers.ising import StochasticIsingGraph
from sc_neurocore.utils.connectomes import ConnectomeGenerator


@dataclass(frozen=True)
class NeuromorphicDemoResult:
    """Results of the six components.

    Attributes
    ----------
    spins : NDArray[np.int8]
        Configuration of a chain of three spins after the annealing, as zeros and ones.
    energy : float
        Its energy.
    activity : NDArray[np.float32]
        Activity of the camera pixels after three events.
    frame : NDArray[np.uint8]
        The activity as bitstreams of ten bits.
    majority : NDArray[np.uint8]
        Gradient bits that most of the three clients sent.
    connections : NDArray[np.int64]
        Adjacency matrix of ten neurons.
    threshold : float
        Threshold of the neuron after 50 steps with a strong input.
    digit : int
        Class that the classifier gives for noise.
    """

    spins: NDArray[np.int8]
    energy: float
    activity: NDArray[np.float32]
    frame: NDArray[np.uint8]
    majority: NDArray[np.uint8]
    connections: NDArray[np.int64]
    threshold: float
    digit: int


def adapted_threshold(steps: int = 50) -> float:
    """Drive a neuron so strongly that it fires in every step.

    Parameters
    ----------
    steps : int, default=50
        Steps of one millisecond.

    Returns
    -------
    float
        The threshold, which began at 1 and rises because the rate is above the target
        of one spike in two steps.
    """
    neuron = HomeostaticLIFNeuron(target_rate=0.5, v_threshold=1.0)
    for _ in range(steps):
        neuron.step(input_current=10.0)
    return neuron.v_threshold


def run_demo() -> NeuromorphicDemoResult:
    """Run the six components and print their results.

    Returns
    -------
    NeuromorphicDemoResult
        What the lines show.
    """
    chain = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]])
    solver = StochasticIsingGraph(num_spins=3, J=chain, temperature=5.0, anneal_rate=0.95)
    spins = solver.solve(n_steps=200)
    energy = solver.get_energy()
    print(f"[1] Ising chain: spins {spins}, energy {energy:.1f} (equal spins, -2.0, are best)")

    camera = DVSInputLayer(height=10, width=10)
    activity = camera.process_events([(5, 5, 10.0, 1), (5, 6, 11.0, 1), (5, 7, 12.0, 1)])
    frame = camera.generate_bitstream_frame(length=10)
    print(f"[2] Event camera: {np.count_nonzero(activity)} active pixels, streams {frame.shape}")

    clients = [
        np.array(bits, dtype=np.uint8)
        for bits in ([1, 1, 0, 0, 1], [1, 0, 0, 0, 1], [0, 1, 0, 1, 0])
    ]
    majority = FederatedAggregator.aggregate_gradients(clients)
    print(f"[3] Majority of three clients: {majority}")

    connections = ConnectomeGenerator.generate_watts_strogatz(
        n_neurons=10, k_neighbors=4, p_rewire=0.1
    )
    print(f"[4] Small-world connectome: {connections.sum()} connections")

    threshold = adapted_threshold()
    print(f"[5] Homeostatic threshold: 1.0 -> {threshold:.4f}")

    digit = SCDigitClassifier().forward(np.random.random((28, 28)))
    print(f"[6] Digit classifier: {digit} (the weights are untrained and the image is noise)")
    return NeuromorphicDemoResult(
        spins, energy, activity, frame, majority, connections, threshold, digit
    )


if __name__ == "__main__":
    run_demo()
