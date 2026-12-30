# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Offline signal processing with a spiking encoder and a rotation layer

"""Turn a rotating ramp into a pair of numbers on the host.

The signal is known at every step. No electrodes, network connection or robot
take part. The two printed values describe the output of a simulation.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from sc_neurocore.core.orchestrator import CognitiveOrchestrator
from sc_neurocore.core.tensor_stream import TensorStream
from sc_neurocore.interfaces.bci import BCIEncoder
from sc_neurocore.quantum.hybrid import QuantumStochasticLayer


def run_agent_demo(steps: int = 5) -> NDArray[np.float64]:
    """Encode eight samples per step and print the two channel means.

    The input starts at 0, 1, ..., 7 and rotates right by one channel per
    step. The encoder scales it to probabilities. A probability p gives
    a rotation of πp and a mean output of cos²(πp/2) before sampling.
    The two random number generators have fixed seeds for repeatable runs.

    Parameters
    ----------
    steps : int, default=5
        Passes through the loop.

    Returns
    -------
    NDArray[np.float64]
        Linear and angular command of each step, from 0 to 1. They are the mean outputs
        of the first and of the last four channels.
    """
    encoder = BCIEncoder(n_channels=8)
    ramp = np.arange(8, dtype=np.float64)
    orchestrator = CognitiveOrchestrator()
    orchestrator.register_module("quantum", QuantumStochasticLayer(n_qubits=8, rng_seed=7))

    commands = np.empty((steps, 2))
    for step in range(steps):
        signal = np.roll(ramp, step)
        bits = TensorStream(encoder.encode(signal, T=256).T, "bitstream")
        channels = orchestrator.execute_pipeline(["quantum"], bits).to_prob()
        linear, angular = float(channels[:4].mean()), float(channels[4:].mean())
        commands[step] = linear, angular
        print(f"Step {step}: linear {linear:.3f}, angular {angular:.3f}")
    return commands


if __name__ == "__main__":
    run_agent_demo()
