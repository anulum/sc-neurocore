# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Neuron driven by a bitstream

"""Drive a stochastic leaky integrate-and-fire neuron with a current that is a bitstream.

The current has only two values. The share of the larger one makes its mean equal to the
wanted input, and the membrane averages over its time constant.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from sc_neurocore.neurons.stochastic_lif import StochasticLIFNeuron
from sc_neurocore.utils.bitstreams import BitstreamEncoder, bitstream_to_probability

Bits = np.ndarray[Any, Any]


def run_bitstream_driven_lif(
    x_input: float,
    x_min: float = 0.0,
    x_max: float = 0.1,
    length: int = 1024,
    neuron_params: dict[str, Any] | None = None,
) -> tuple[Bits, Bits, float, float]:
    """Encode an input current as a bitstream and give it to a neuron bit by bit.

    Parameters
    ----------
    x_input : float
        Mean input current, from ``x_min`` to ``x_max``.
    x_min : float, default=0.0
        Current of a 0.
    x_max : float, default=0.1
        Current of a 1.
    length : int, default=1024
        Number of bits, one per time step of the neuron.
    neuron_params : dict[str, Any] | None, default=None
        Arguments of :class:`StochasticLIFNeuron`.

    Returns
    -------
    tuple[Bits, Bits, float, float]
        Bits of the input, spikes, and the share of ones in each of them.
    """
    encoder = BitstreamEncoder(x_min=x_min, x_max=x_max, length=length, seed=123)
    input_bits = encoder.encode(x_input)
    neuron = StochasticLIFNeuron(**(neuron_params or {}))
    currents = np.where(input_bits == 1, x_max, x_min)
    spike_bits = np.array([neuron.step(float(current)) for current in currents], dtype=np.uint8)
    return (
        input_bits,
        spike_bits,
        bitstream_to_probability(input_bits),
        bitstream_to_probability(spike_bits),
    )


def demo() -> tuple[Bits, Bits, float, float]:
    """Drive a neuron with a mean current of 0.06 for 2000 steps and print the shares.

    Returns
    -------
    tuple[Bits, Bits, float, float]
        Results of :func:`run_bitstream_driven_lif`.
    """
    x_input, length = 0.06, 2000
    params = {
        "v_rest": 0.0,
        "v_reset": 0.0,
        "v_threshold": 1.0,
        "tau_mem": 20.0,
        "dt": 1.0,
        "noise_std": 0.05,
        "resistance": 1.0,
        "seed": 42,
    }
    result = run_bitstream_driven_lif(x_input, length=length, neuron_params=params)
    _, spike_bits, p_in, p_fire = result
    print(f"Input scalar x_input = {x_input}")
    print(f"Estimated input p_in = {p_in:.3f}")
    print(f"Estimated firing p_fire = {p_fire:.3f}")
    print(f"Total spikes: {spike_bits.sum()} / {length}")
    return result


if __name__ == "__main__":
    demo()
