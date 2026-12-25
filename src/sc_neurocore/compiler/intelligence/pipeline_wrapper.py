# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Pipeline wrapper generator

"""Write a wrapper that puts registers before and behind a neuron."""

from __future__ import annotations

from collections.abc import Mapping

from ._neuron_instance import wrapped_neuron

_OWN_NAMES = ("I", "valid_in", "valid_out", "latency", "valid_pipe", "core", "spike_reg")


def generate_pipeline_wrapper(
    module_name: str,
    equations: dict[str, str],
    *,
    data_width: int = 16,
    target: str = "artix7",
    stages: int | None = None,
    params: Mapping[str, int] | None = None,
) -> str:
    """Write a neuron module with registers before its inputs and behind its outputs.

    The neuron takes one step per accepted sample, that is per clock with ``en`` and
    ``valid_in`` high, and ``valid_out`` marks the clock with the result of that step.
    Samples under way go on while ``en`` is low.

    The registers cut the paths from and to the logic around the neuron. The path from
    its states back to themselves stays inside one clock: it sets the highest frequency
    of the neuron, and no stage shortens it.
    :func:`~sc_neurocore.compiler.static_analysis.pipeline_analysis` estimates it.

    Parameters
    ----------
    module_name : str
        Name of a neuron module compiled with ``control_ports=True``.
    equations : dict[str, str]
        Right-hand side by state. The keys are the states that the wrapper puts out.
    data_width : int, default=16
        Data width of the inner module.
    target : str, default="artix7"
        Platform whose highest frequency chooses ``stages``.
    stages : int | None, default=None
        Registers before the inputs, at least one; 0 gives one. Left out, the number of
        multiplies and divides in a row that do not fit one clock of ``target`` sets it.
    params : Mapping[str, int] | None, default=None
        Bit width of every parameter input of the module, as
        ``NeuronPorts.parameter_widths`` gives it. The wrapper has the same inputs and
        delays them with the current, so a sample meets the parameters of its own clock.

    Returns
    -------
    str
        Synthesisable module ``<module_name>_pipe`` with the ports of the neuron, the
        input ``valid_in`` and the outputs ``valid_out`` and ``latency``, the constant
        number of rising edges from a sample to its result: ``stages + 2``.

    Raises
    ------
    ValueError
        If ``stages`` is negative or no integer, a name is no identifier, a name would be
        declared twice, there is no equation or a width is not a positive integer.
    KeyError
        If ``target`` is no known platform.
    """
    from ..platforms import get_profile
    from ..static_analysis import critical_path_depth, pipeline_stages_needed

    frequency = get_profile(target).max_freq_mhz or 100
    depth = max(map(critical_path_depth, equations.values()), default=0)
    if stages is None:
        stages = pipeline_stages_needed(depth, frequency)
    if type(stages) is not int or stages < 0:
        raise ValueError(f"stages must be an integer of at least 0, got {stages!r}")
    stages = max(1, stages)
    latency = stages + 2
    piped = {"I": data_width, **(params or {})}
    neuron = wrapped_neuron(
        module_name,
        data_width,
        equations,
        params,
        own=[
            *_OWN_NAMES,
            *(f"{name}_pipe_{stage}" for name in piped for stage in range(stages)),
            *(f"{state}_reg" for state in equations),
        ],
        suffixes=("_core",),
    )
    last = stages - 1
    lines = [
        f"// Auto-generated pipeline wrapper for {neuron.module}",
        f"// SC-NeuroCore — {stages} input stages, result after {latency} clock edges",
        "// The path from the states back to themselves stays inside one clock. Multiplies",
        f"// and divides in a row on it: {depth}. No stage shortens it.",
        "",
        f"module {neuron.module}_pipe (",
        "    input  wire clk,",
        "    input  wire rst,",
        "    input  wire en,",
        "    input  wire valid_in,",
        *neuron.inputs(),
        *(f"    output wire {neuron.word} {state}_out," for state in neuron.states),
        "    output wire spike_out,",
        "    output wire valid_out,",
        f"    output wire [{latency.bit_length() - 1}:0] latency",
        ");",
        "",
        f"    assign latency = {latency.bit_length()}'d{latency};",
        "",
        "    // ── Valid pipeline: which registers hold a sample or its result ──",
        f"    reg [{latency - 1}:0] valid_pipe;",
        "    always @(posedge clk or posedge rst) begin",
        "        if (rst)",
        "            valid_pipe <= 0;",
        "        else",
        f"            valid_pipe <= {{valid_pipe[{latency - 2}:0], en & valid_in}};",
        "    end",
        f"    assign valid_out = valid_pipe[{latency - 1}];",
        "",
        "    // ── Input pipeline registers ──",
    ]
    for name, width in piped.items():
        lines += [f"    reg signed [{width - 1}:0] {name}_pipe_{stage};" for stage in range(stages)]
    lines.append("    always @(posedge clk) begin")
    for name in piped:
        lines.append(f"        {name}_pipe_0 <= {'I_t' if name == 'I' else name};")
        lines += [
            f"        {name}_pipe_{stage} <= {name}_pipe_{stage - 1};" for stage in range(1, stages)
        ]
    lines += [
        "    end",
        "",
        "    // ── Neuron: one step per sample ──",
        *neuron.instance(
            "core",
            clock="clk",
            enable=f"valid_pipe[{last}]",
            current=f"I_pipe_{last}",
            suffix="_core",
            param_suffix=f"_pipe_{last}",
        ),
        "",
        "    // ── Output register ──",
        *(f"    reg {neuron.word} {state}_reg;" for state in neuron.states),
        "    reg spike_reg;",
        "    always @(posedge clk) begin",
        *(f"        {state}_reg <= {state}_core;" for state in neuron.states),
        "    end",
        "    always @(posedge clk or posedge rst) begin",
        "        if (rst)",
        "            spike_reg <= 1'b0;",
        "        else",
        "            spike_reg <= spike_core;",
        "    end",
        *(f"    assign {state}_out = {state}_reg;" for state in neuron.states),
        "    assign spike_out = spike_reg;",
        "",
        "endmodule",
    ]
    return "\n".join(lines)
