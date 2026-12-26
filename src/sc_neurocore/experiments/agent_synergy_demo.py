# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Agent Synergy Demo

"""Pass a signal from an electrode input through an orchestrated layer to a motor command.

No device takes part. The bridge for the electrodes returns random numbers, the layer
computes the measurement probability of rotated qubits on the host, and the robot node
publishes nothing.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from sc_neurocore.core.orchestrator import CognitiveOrchestrator
from sc_neurocore.core.tensor_stream import TensorStream
from sc_neurocore.interfaces.bci import BCIEncoder
from sc_neurocore.interfaces.real_world import LSLBridge, ROS2Node
from sc_neurocore.quantum.hybrid import QuantumStochasticLayer


def run_agent_demo(steps: int = 5) -> NDArray[np.float64]:
    """Run the control loop and print each command.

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
    electrodes = LSLBridge()
    encoder = BCIEncoder(n_channels=8)
    robot = ROS2Node()
    orchestrator = CognitiveOrchestrator()
    orchestrator.register_module("quantum", QuantumStochasticLayer(n_qubits=8))

    commands = np.empty((steps, 2))
    for step in range(steps):
        signal = electrodes.receive_chunk(max_samples=100)
        bits = TensorStream(encoder.encode_to_bitstream(signal, length=256), "bitstream")
        channels = orchestrator.execute_pipeline(["quantum"], bits).to_prob()
        linear, angular = float(channels[:4].mean()), float(channels[4:].mean())
        robot.publish_cmd_vel(linear, angular)
        commands[step] = linear, angular
        print(f"Step {step}: linear {linear:.3f}, angular {angular:.3f}")
    return commands


if __name__ == "__main__":
    run_agent_demo()
