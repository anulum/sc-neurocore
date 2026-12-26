# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Noisy neuron at constant current

"""Count the spikes of a noisy leaky integrate-and-fire neuron at constant current.

The current of 0.06 drives the membrane to 1.2 times the threshold, so the neuron
fires nearly regularly, and the membrane noise varies its intervals. The spike train
is not a Poisson process; the module keeps its former name.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from sc_neurocore.neurons.stochastic_lif import StochasticLIFNeuron


def run_demo(steps: int = 2000, current: float = 0.06) -> NDArray[np.int64]:
    """Simulate the neuron, print its spike count and rate, and return the train.

    Parameters
    ----------
    steps : int, default=2000
        Steps of one millisecond.
    current : float, default=0.06
        Constant input current.

    Returns
    -------
    NDArray[np.int64]
        One entry per step, 1 where the neuron fired.
    """
    neuron = StochasticLIFNeuron(
        v_rest=0.0,
        v_reset=0.0,
        v_threshold=1.0,
        tau_mem=20.0,
        dt=1.0,
        noise_std=0.1,
        resistance=1.0,
        seed=42,
    )
    spikes = np.array([neuron.step(current) for _ in range(steps)], dtype=np.int64)
    rate_hz = spikes.sum() / (steps * neuron.dt) * 1000.0
    print(f"Total spikes: {spikes.sum()}, firing rate: {rate_hz:.2f} Hz")
    return spikes


if __name__ == "__main__":
    run_demo()
