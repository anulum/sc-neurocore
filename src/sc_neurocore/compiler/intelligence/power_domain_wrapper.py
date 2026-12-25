# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Power domain wrapper generator

"""Write a wrapper that stops the clock of a neuron while it is idle or asleep."""

from __future__ import annotations

from collections.abc import Mapping

from ._neuron_instance import wrapped_neuron

_OWN_NAMES = (
    "power_down",
    "power_state",
    "wakeup_cnt",
    "active",
    "clk_enable",
    "gated_clk",
    "stepped",
    "core",
)


def generate_power_domain_wrapper(
    module_name: str,
    *,
    data_width: int = 16,
    state_vars: list[str] | None = None,
    always_on_signals: list[str] | None = None,
    wakeup_cycles: int = 4,
    params: Mapping[str, int] | None = None,
) -> str:
    """Write a neuron module behind a gated clock with a sleep request.

    The clock of the neuron runs only in clocks in which it steps. While ``en`` is low
    or ``power_down`` is high its registers do not switch and keep their words, so the
    neuron goes on where it stopped. The wrapper does not switch the supply: a design
    that does needs retention registers, which
    :func:`~sc_neurocore.compiler.intelligence.generate_power_intent` requests.

    Parameters
    ----------
    module_name : str
        Name of a neuron module compiled with ``control_ports=True``.
    data_width : int, default=16
        Data width of the inner module.
    state_vars : list[str] | None, default=None
        States that the wrapper puts out, as
        :class:`~sc_neurocore.compiler.neuron_ports.NeuronPorts` lists them. Defaults to
        ``["v"]``.
    always_on_signals : list[str] | None, default=None
        Outputs that logic outside the gated clock drives. ``["spike_out"]``, the
        default, is the only choice.
    wakeup_cycles : int, default=4
        Rising clock edges without ``power_down`` before the neuron may step again, at
        least 1. The wait also follows a reset.
    params : Mapping[str, int] | None, default=None
        Bit width of every parameter input of the module, as
        ``NeuronPorts.parameter_widths`` gives it. The wrapper has the same inputs.

    Returns
    -------
    str
        Synthesisable module ``<module_name>_pg`` with the ports of the neuron, the input
        ``power_down`` and the output ``power_state``, which is 0 when the neuron may
        step. Drive the inputs from registers on the rising edge of ``clk``.

    Raises
    ------
    ValueError
        If ``wakeup_cycles`` is not a positive integer, ``always_on_signals`` names
        anything but ``spike_out``, a name is no identifier, a name would be declared
        twice or a width is not a positive integer.
    """
    if always_on_signals not in (None, ["spike_out"]):
        raise ValueError(f"always_on_signals can only be ['spike_out'], got {always_on_signals!r}")
    if type(wakeup_cycles) is not int or wakeup_cycles < 1:
        raise ValueError(f"wakeup_cycles must be a positive integer, got {wakeup_cycles!r}")
    neuron = wrapped_neuron(
        module_name, data_width, state_vars, params, own=_OWN_NAMES, suffixes=("_core",)
    )
    last = wakeup_cycles - 1
    bits = max(1, last.bit_length())
    return "\n".join(
        [
            f"// Auto-generated power domain wrapper for {neuron.module}",
            "// SC-NeuroCore — clock gating for idle neurons; the supply stays on",
            f"// Wake-up: {wakeup_cycles} clock edges",
            "",
            f"module {neuron.module}_pg (",
            "    input  wire clk,",
            "    input  wire rst,",
            "    input  wire en,",
            "    input  wire power_down,     // Active-high sleep request",
            *neuron.inputs(),
            *(f"    output wire {neuron.word} {state}_out," for state in neuron.states),
            "    output wire spike_out,",
            "    output wire power_state     // 0=may step, 1=asleep or waking",
            ");",
            "",
            "    // ── Wake-up sequencer ──",
            f"    reg [{bits - 1}:0] wakeup_cnt;",
            "    reg  active;",
            "    always @(posedge clk or posedge rst) begin",
            "        if (rst) begin",
            "            wakeup_cnt <= 0;",
            "            active <= 1'b0;",
            "        end else if (power_down) begin",
            "            wakeup_cnt <= 0;",
            "            active <= 1'b0;",
            "        end else if (!active) begin",
            f"            if (wakeup_cnt == {bits}'d{last})",
            "                active <= 1'b1;",
            "            else",
            "                wakeup_cnt <= wakeup_cnt + 1'b1;",
            "        end",
            "    end",
            "    assign power_state = ~active;",
            "",
            "    // ── Clock gating ──",
            "    // The enable changes on the falling edge, so a step gets a whole clock pulse;",
            "    // a reset can cut one short and holds the neuron at the same time",
            "    reg  clk_enable;",
            "    always @(negedge clk or posedge rst) begin",
            "        if (rst)",
            "            clk_enable <= 1'b0;",
            "        else",
            "            clk_enable <= en & active & ~power_down;",
            "    end",
            "    wire gated_clk = clk & clk_enable;",
            "",
            "    // ── Neuron (gated clock domain) ──",
            *neuron.instance("core", clock="gated_clk", enable="en", current="I_t", suffix="_core"),
            *(f"    assign {state}_out = {state}_core;" for state in neuron.states),
            "",
            "    // ── Always-on domain (ungated) ──",
            "    // A stopped clock leaves the spike register high: only a step just made counts",
            "    reg  stepped;",
            "    always @(posedge clk or posedge rst) begin",
            "        if (rst)",
            "            stepped <= 1'b0;",
            "        else",
            "            stepped <= clk_enable;",
            "    end",
            "    assign spike_out = spike_core & stepped;",
            "",
            "endmodule",
        ]
    )
