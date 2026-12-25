# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — TMR wrapper generator

"""Write a wrapper that runs three copies of a neuron and votes on their outputs."""

from __future__ import annotations

from collections.abc import Mapping

from ._neuron_instance import WrappedNeuron, wrapped_neuron

_COPIES = ("a", "b", "c")
# Equal copies are merged otherwise: Vivado 2025.2 builds a neuron once for all three,
# and Yosys 0.33, which knows keep_hierarchy only, the registers that follow the inputs.
_KEEP = '    (* keep_hierarchy = "yes", dont_touch = "true" *)'


def _majority(name: str) -> str:
    """Return the word that at least two of three copies agree on, bit by bit."""
    a, b, c = (f"{name}_{copy}" for copy in _COPIES)
    return f"({a} & {b}) | ({b} & {c}) | ({a} & {c})"


def _voted_states(neuron: WrappedNeuron, voter: str) -> list[str]:
    """Return the assignments of the voted states."""
    lines = []
    for state in neuron.states:
        if voter == "majority":
            lines.append(f"    assign {state}_voted = {_majority(state)};")
            continue
        a, b, c = (f"{state}_{copy}" for copy in _COPIES)
        lines += [
            "    // Median: the value between the other two",
            f"    assign {state}_voted = ({a} < {b})",
            f"        ? (({b} < {c}) ? {b} : (({a} < {c}) ? {c} : {a}))",
            f"        : (({a} < {c}) ? {a} : (({b} < {c}) ? {c} : {b}));",
        ]
    return lines


def generate_tmr_wrapper(
    module_name: str,
    *,
    data_width: int = 16,
    state_vars: list[str] | None = None,
    voter: str = "majority",
    params: Mapping[str, int] | None = None,
) -> str:
    """Write three copies of a neuron module and a voter on their outputs.

    A flipped bit in the registers of one copy does not reach the outputs. That
    copy keeps its own history afterwards, so ``seu_detected`` stays high until its
    outputs agree again; a reset aligns the copies. The voter itself is not
    tripled. The attributes ``keep_hierarchy`` and ``dont_touch`` ask the synthesis
    tool to leave the copies apart; without them it may build one copy for all three.
    Count the registers after synthesis, and place each copy in a region of its own.

    Parameters
    ----------
    module_name : str
        Name of a neuron module compiled with ``control_ports=True``.
    data_width : int, default=16
        Data width of the inner module.
    state_vars : list[str] | None, default=None
        States to vote on, as :class:`~sc_neurocore.compiler.neuron_ports.NeuronPorts`
        lists them. Defaults to ``["v"]``.
    voter : str, default="majority"
        Voter type for the states: ``"majority"`` (each bit 2-of-3) or ``"median"``
        (middle value). The spike is voted by majority in both.
    params : Mapping[str, int] | None, default=None
        Bit width of every parameter input of the module, as
        ``NeuronPorts.parameter_widths`` gives it. The wrapper has the same inputs.

    Returns
    -------
    str
        Synthesisable module ``<module_name>_tmr`` with the inputs of the neuron and
        the outputs ``<state>_voted``, ``spike_out`` and ``seu_detected``.

    Raises
    ------
    ValueError
        If the voter is unknown, a name is no identifier, a name would be declared
        twice or a width is not a positive integer.
    """
    if voter not in ("majority", "median"):
        raise ValueError(f"voter must be 'majority' or 'median', got {voter!r}")
    voted = [f"{state}_voted" for state in state_vars or ["v"]]
    neuron = wrapped_neuron(
        module_name,
        data_width,
        state_vars,
        params,
        own=("seu_detected", *voted, *(f"inst_{copy}" for copy in _COPIES)),
        suffixes=[f"_{copy}" for copy in _COPIES],
    )
    outputs = [*neuron.states, "spike"]
    mismatch = [f"({name}_a != {name}_{copy})" for name in outputs for copy in ("b", "c")]
    lines = [
        f"// Auto-generated TMR wrapper for {neuron.module}",
        "// SC-NeuroCore SEU mitigation — Triple Modular Redundancy",
        f"// Voter: {voter}",
        "// DO-254 DAL-A and IEC 61508 SIL-4 need evidence that this text does not give",
        "// IMPORTANT: Place each instance in a separate region (PBLOCK)",
        "",
        f"module {neuron.module}_tmr (",
        "    input  wire clk,",
        "    input  wire rst,",
        "    input  wire en,",
        *neuron.inputs(),
        *(f"    output wire {neuron.word} {state}_voted," for state in neuron.states),
        "    output wire spike_out,",
        "    output wire seu_detected",
        ");",
        "",
    ]
    for copy in _COPIES:
        instance = neuron.instance(
            f"inst_{copy}", clock="clk", enable="en", current="I_t", suffix=f"_{copy}"
        )
        wires = len(neuron.states) + 1
        lines += [f"    // ── Instance {copy.upper()} ──", *instance[:wires], _KEEP]
        lines += [*instance[wires:], ""]
    lines += [
        "    // ── Voter ──",
        *_voted_states(neuron, voter),
        f"    assign spike_out = {_majority('spike')};",
        f"    assign seu_detected = {' | '.join(mismatch)};",
        "",
        "endmodule",
    ]
    return "\n".join(lines)
