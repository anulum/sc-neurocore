# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Ports of a compiled neuron

"""Name the ports by which a generated wrapper drives a compiled neuron."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import NamedTuple

from ..hdl_gen._ident import equation_ident
from ..neurons.equation_builder import EquationNeuron
from .equation_lowering import prepare_neuron
from .verilog_compiler_config import Q88


def parameter_ports(neuron: EquationNeuron) -> dict[str, str]:
    """Return the Verilog name ``P_<NAME>`` of every parameter and constant.

    Two names that differ only in case, such as the capacitance ``C`` and the reset
    voltage ``c`` of the Izhikevich 2007 model, keep their case or gain a number, so
    that no two share one Verilog name.

    Parameters
    ----------
    neuron : EquationNeuron
        The model whose parameters are named.

    Returns
    -------
    dict[str, str]
        Verilog name by model name, in the order of the module.
    """
    names: dict[str, str] = {}
    for name in {**neuron.parameters, **neuron.constants}:
        safe = equation_ident(name, state=False)
        candidates = [f"P_{safe.upper()}", f"P_{safe}"]
        suffix = 2
        while candidates[0] in names.values():
            candidates.pop(0)
            candidates.append(f"P_{safe}_{suffix}")
            suffix += 1
        names[name] = candidates[0]
    return names


def checked_param_ports(neuron: EquationNeuron, param_ports: Sequence[str]) -> tuple[str, ...]:
    """Return the names to carry on input ports, refusing what the model does not have.

    Parameters
    ----------
    neuron : EquationNeuron
        The model given to the compiler.
    param_ports : Sequence[str]
        Names of its parameters and constants.

    Returns
    -------
    tuple[str, ...]
        The names in the given order.

    Raises
    ------
    TypeError
        If the names come as one text or are not all text.
    ValueError
        If a name appears twice or is not a parameter of the model.
    """
    if isinstance(param_ports, (str, bytes)):
        raise TypeError("param_ports must be a sequence of parameter-name strings, not text")
    names = tuple(param_ports)
    if any(type(name) is not str for name in names):
        raise TypeError("param_ports entries must all be strings")
    if len(names) != len(set(names)):
        raise ValueError("param_ports must not contain duplicates")
    unknown = sorted(set(names) - {*neuron.parameters, *neuron.constants})
    if unknown:
        raise ValueError(f"param_ports names are not parameters of {neuron!r}: {unknown}")
    return names


@dataclass(frozen=True, slots=True)
class NeuronPorts:
    """Ports of a module compiled with ``control_ports=True``.

    Every such module has the inputs ``clk``, ``rst`` (active high, takes effect at
    once), ``en`` (one step per clock while high) and ``I_t``, one input per entry of
    ``parameters``, the output ``spike_out`` and one output ``<state>_out`` per entry
    of ``states``. A model with a graded spike adds ``spike_value_out`` and a module
    with registered products adds ``latency``; the generated wrappers use neither.

    Attributes
    ----------
    data_width : int
        Width of ``I_t``, the parameters and the states.
    fraction : int
        Number of fractional bits in each of them.
    states : tuple[str, ...]
        State names as the output ports carry them, without ``_out``.
    parameters : Mapping[str, int]
        The model's own value of each parameter port as an unsigned register word.
    """

    data_width: int
    fraction: int
    states: tuple[str, ...]
    parameters: Mapping[str, int]

    @property
    def parameter_widths(self) -> dict[str, int]:
        """Bit width by parameter port, as the bus wrapper generator takes it."""
        return dict.fromkeys(self.parameters, self.data_width)


class ControlText(NamedTuple):
    """Verilog in which a module for a wrapper differs from a standalone one.

    Attributes
    ----------
    ports : tuple[str, ...]
        Lines that declare the reset and the enable.
    reset_edge : str
        Edge of the reset in the sensitivity list of a register.
    in_reset : str
        Condition under which a register takes its reset value.
    running : str
        Line that opens the branch of a clock step.
    idle : tuple[str, ...]
        Lines of the branch for a clock without the enable.
    """

    ports: tuple[str, ...]
    reset_edge: str
    in_reset: str
    running: str
    idle: tuple[str, ...]


def control_text(
    control_ports: bool, data_width: int, *, graded: bool, clock_enable: bool = False
) -> ControlText:
    """Write the reset and the enable of a compiled neuron.

    Parameters
    ----------
    control_ports : bool
        Whether a wrapper drives the module: ``rst`` is active high and ``en`` starts a step.
        A standalone module has the active-low reset ``rst_n``.
    data_width : int
        Bit width of the spike value.
    graded : bool
        Whether a spike carries a value.
    clock_enable : bool, default=False
        Whether a standalone module steps only on a clock with ``en`` rather than on
        every clock.

    Returns
    -------
    ControlText
        The texts. A clock without the enable changes no state. It ends a spike pulse in
        a module for a wrapper and keeps the spike of a standalone module.

    Raises
    ------
    ValueError
        Both ``control_ports`` and ``clock_enable`` are set.
    """
    if control_ports and clock_enable:
        raise ValueError("control_ports already gives the module an enable; leave clock_enable out")
    if clock_enable:
        ports: tuple[str, ...] = ("    input wire rst_n,", "    input wire en,")
        return ControlText(ports, "negedge rst_n", "!rst_n", "end else if (en) begin", ())
    if not control_ports:
        ports = ("    input wire rst_n,",)
        return ControlText(ports, "negedge rst_n", "!rst_n", "end else begin", ())
    idle: tuple[str, ...] = ("    end else begin", "        spike_out <= 1'b0;")
    if graded:
        idle += (f"        spike_value_out <= {data_width}'sd0;",)
    ports = ("    input wire rst,", "    input wire en,")
    return ControlText(ports, "posedge rst", "rst", "end else if (en) begin", idle)


def neuron_ports(
    neuron: EquationNeuron,
    data_width: int = 16,
    fraction: int = 8,
    *,
    param_ports: Sequence[str] = (),
) -> NeuronPorts:
    """Describe the module ``compile_to_verilog(..., control_ports=True)`` writes.

    Parameters
    ----------
    neuron : EquationNeuron
        The model given to the compiler.
    data_width : int, default=16
        The width given to the compiler.
    fraction : int, default=8
        The number of fractional bits given to the compiler.
    param_ports : Sequence[str], default=()
        The parameters given to the compiler as inputs.

    Returns
    -------
    NeuronPorts
        States and parameter inputs with the values of the model.
    """
    q = Q88(data_width, fraction)
    names = checked_param_ports(neuron, param_ports)
    lowered = prepare_neuron(neuron, q=q, param_ports=names)
    ports = parameter_ports(lowered)
    values = {**lowered.parameters, **lowered.constants}
    return NeuronPorts(
        data_width=data_width,
        fraction=fraction,
        states=tuple(equation_ident(name, state=True) for name in lowered.equations),
        parameters=MappingProxyType({ports[name]: q.encode(values[name]) for name in names}),
    )
