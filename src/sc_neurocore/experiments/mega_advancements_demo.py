# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Mega Advancements Demo

"""Six further components, one after another.

A recurrent reservoir, a synapse that learns from a reward, faults in a bitstream,
attention, generated Verilog and an associative memory of binary hypervectors.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from sc_neurocore.hdc.base import AssociativeMemory, HDCEncoder
from sc_neurocore.hdl_gen.verilog_generator import VerilogGenerator
from sc_neurocore.layers.attention import StochasticAttention
from sc_neurocore.layers.recurrent import SCRecurrentLayer
from sc_neurocore.synapses.r_stdp import RewardModulatedSTDPSynapse
from sc_neurocore.utils.fault_injection import FaultInjector


@dataclass(frozen=True)
class AdvancementsDemoResult:
    """Results of the six components.

    Attributes
    ----------
    reservoir : NDArray[np.float64]
        State of five neurons after one input.
    rewarded_weight : float
        Weight, first 0.5, after a coincidence and a reward of 1.
    flipped : float
        Share of 1,000 bits that changed at an error rate of 0.3.
    attended : NDArray[np.float64]
        Mean of the five value rows, weighted by the attention.
    values : NDArray[np.float64]
        The five value rows.
    verilog : str
        Generated top module with two dense layers.
    recalled : str
        Name that the memory finds for the vector of "cat" with a tenth of its bits wrong.
    """

    reservoir: NDArray[np.float64]
    rewarded_weight: float
    flipped: float
    attended: NDArray[np.float64]
    values: NDArray[np.float64]
    verilog: str
    recalled: str


def rewarded_weight(reward: float = 1.0) -> float:
    """Let both sides of a synapse fire once and give a reward.

    Parameters
    ----------
    reward : float, default=1.0
        Global reward. The weight changes by learning rate, reward and trace.

    Returns
    -------
    float
        The weight, which began at 0.5.
    """
    synapse = RewardModulatedSTDPSynapse(w_min=0.0, w_max=1.0, w=0.5)
    synapse.process_step(1, 1)
    synapse.apply_reward(reward)
    return synapse.w


def two_layer_verilog() -> str:
    """Generate a top module with dense layers of 64 and 10 neurons.

    Returns
    -------
    str
        Verilog source.
    """
    generator = VerilogGenerator("my_sc_chip")
    generator.add_layer("Dense", "L1", {"n_neurons": 64})
    generator.add_layer("Dense", "L2", {"n_neurons": 10})
    return generator.generate()


def recalled_name(damage: float = 0.1) -> str:
    """Look up a damaged hypervector in a memory with two entries.

    Parameters
    ----------
    damage : float, default=0.1
        Share of the 1,000 bits that are flipped before the lookup.

    Returns
    -------
    str
        Name of the nearest entry; the damaged one is "cat".
    """
    encoder = HDCEncoder(dim=1000)
    memory = AssociativeMemory()
    for name in ("cat", "dog"):
        memory.store(name, encoder.item(name))
    return str(memory.query(FaultInjector.inject_bit_flips(encoder.item("cat"), damage)))


def run_demo() -> AdvancementsDemoResult:
    """Run the six components and print their results.

    Returns
    -------
    AdvancementsDemoResult
        What the lines show.
    """
    reservoir = SCRecurrentLayer(n_inputs=4, n_neurons=5).step(np.array([0.1, 0.8, 0.1, 0.5]))
    print("[1] Reservoir state: [" + " ".join(f"{value:.3f}" for value in reservoir) + "]")

    weight = rewarded_weight()
    print(f"[2] Weight after a reward: 0.5 -> {weight:.4f}")

    flipped = float(FaultInjector.inject_bit_flips(np.zeros(1000, dtype=np.uint8), 0.3).mean())
    print(f"[3] Flipped bits: {flipped:.1%} at an error rate of 30%")

    query, keys, values = np.random.rand(1, 4), np.random.rand(5, 4), np.random.rand(5, 4)
    attended = StochasticAttention(dim_k=4).forward(query, keys, values)
    print("[4] Attention output: [" + " ".join(f"{value:.3f}" for value in attended[0]) + "]")

    verilog = two_layer_verilog()
    print(f"[5] Verilog: {verilog.splitlines()[0]} ... {len(verilog.splitlines())} lines")

    recalled = recalled_name()
    print(f"[6] Memory: a damaged 'cat' is recalled as {recalled!r}")
    return AdvancementsDemoResult(reservoir, weight, flipped, attended, values, verilog, recalled)


if __name__ == "__main__":
    run_demo()
