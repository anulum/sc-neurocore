# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Neurons for the wrapper tests

"""Compile the neurons that the generated wrappers are simulated with."""

from __future__ import annotations

from dataclasses import dataclass

from sc_neurocore.compiler.equation_compiler import compile_to_verilog
from sc_neurocore.compiler.neuron_ports import NeuronPorts, neuron_ports
from sc_neurocore.neurons.equation_builder import EquationNeuron, from_equations


@dataclass(frozen=True)
class CompiledNeuron:
    """A module with control ports and the description of its ports."""

    name: str
    ports: NeuronPorts
    verilog: str


def leaky(*param_ports: str) -> CompiledNeuron:
    """Compile a leaky neuron with one state that fires every few steps at 2.5."""
    neuron = from_equations(
        "dv/dt = -(v - E_L)/tau_m + I/C",
        threshold="v > -50",
        reset="v = -65",
        params={"E_L": -65, "tau_m": 10, "C": 1},
        init={"v": -65},
        dt=1.0,
    )
    return _compiled("leaky", neuron, param_ports)


def adapting() -> CompiledNeuron:
    """Compile a neuron with a second, slower state that every spike raises."""
    neuron = from_equations(
        "dv/dt = -(v + 65)/8 - w + I",
        "dw/dt = -w/32",
        threshold="v > -50",
        reset="v = -65; w = w + 0.5",
        params={},
        init={"v": -65, "w": 0.25},
        dt=1.0,
    )
    return _compiled("adapting", neuron, ())


def _compiled(name: str, neuron: EquationNeuron, param_ports: tuple[str, ...]) -> CompiledNeuron:
    """Compile the module that a wrapper drives."""
    verilog = compile_to_verilog(
        neuron, module_name=name, control_ports=True, param_ports=param_ports
    )
    return CompiledNeuron(name, neuron_ports(neuron, param_ports=param_ports), verilog)
