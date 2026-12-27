# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Network-level formal property compiler

"""Turn the contracts of a spiking network into SystemVerilog monitors and a proof top."""

from __future__ import annotations

from collections.abc import Sequence

from .network_properties import (
    DenseLIFNetworkSpec,
    NetworkAntagonisticOutputExclusion,
    NetworkOutputTemporalSeparation,
    NetworkPopulationCoactivationCap,
    NetworkPopulationInactivityBound,
    NetworkPopulationSilenceAfterCoactivation,
    NetworkRateBound,
    NetworkRefractoryInvariant,
)

#: Contract that one of the ``compile_network_*_sva`` functions turns into a monitor.
NetworkContract = (
    NetworkRateBound
    | NetworkRefractoryInvariant
    | NetworkAntagonisticOutputExclusion
    | NetworkOutputTemporalSeparation
    | NetworkPopulationCoactivationCap
    | NetworkPopulationSilenceAfterCoactivation
    | NetworkPopulationInactivityBound
)

_MONITOR_KINDS: dict[type[NetworkContract], str] = {
    NetworkRateBound: "rate_bound",
    NetworkRefractoryInvariant: "refractory",
    NetworkAntagonisticOutputExclusion: "antagonistic",
    NetworkOutputTemporalSeparation: "temporal_separation",
    NetworkPopulationCoactivationCap: "population_coactivation",
    NetworkPopulationSilenceAfterCoactivation: "population_silence",
    NetworkPopulationInactivityBound: "population_inactivity",
}


def _monitor_module(network: DenseLIFNetworkSpec, contract: NetworkContract) -> str:
    """Name the module that watches one contract of a network."""
    return f"{network.name}_{_MONITOR_KINDS[type(contract)]}_sva"


def _monitor_ports(network: DenseLIFNetworkSpec) -> str:
    """Connect the ports of a monitor to the signals of the same names."""
    names = (
        network.clock_name,
        network.reset_name,
        network.timestep_name,
        network.output_signal,
    )
    return ", ".join(f".{name}({name})" for name in names)


def _bind_statement(network: DenseLIFNetworkSpec, module_name: str) -> list[str]:
    """Bind a monitor into the network for the tools that read ``bind``.

    Yosys 0.33 reads the statement and ignores it, Yosys 0.70 refuses it. For Yosys
    :func:`compile_network_proof_top` holds an instance of the monitor instead.
    """
    ports = _monitor_ports(network)
    return [
        "`ifndef YOSYS",
        f"bind {network.name} {module_name} {module_name}_i ({ports});",
        "`endif",
    ]


def compile_network_proof_top(
    network: DenseLIFNetworkSpec,
    contracts: Sequence[NetworkContract],
) -> str:
    """Compile the module that a proof of the contracts of a network starts from.

    The module holds the network and one monitor for each contract, and leaves the inputs
    free. It assumes that the reset is active in the first cycle: without that a proof would
    start from states that the network never reaches. For ``cover`` it asks for a spike of
    each output, so that a contract on an output that never spikes does not pass unseen.

    Parameters
    ----------
    network : DenseLIFNetworkSpec
        Network that :func:`compile_dense_lif_fixture_rtl` compiled.
    contracts : Sequence[NetworkContract]
        Contracts whose monitors the ``compile_network_*_sva`` functions compiled, at
        most one of each kind: the kind gives the monitor its module name.

    Returns
    -------
    str
        SystemVerilog source of the module ``<network>_proof``.

    Raises
    ------
    ValueError
        Two of the contracts are of the same kind.
    """
    clock, reset, valid = network.clock_name, network.reset_name, network.timestep_name
    spikes = network.output_signal
    ports = _monitor_ports(network)
    monitors = [_monitor_module(network, contract) for contract in contracts]
    if len(set(monitors)) < len(monitors):
        raise ValueError("a proof top holds at most one contract of each kind")
    return "\n".join(
        [
            "// SC-NeuroCore network proof top",
            "// Holds the network and its monitors; the reset is active in the first cycle.",
            f"module {network.name}_proof (",
            f"    input logic {clock},",
            f"    input logic {reset},",
            f"    input logic {valid},",
            f"    input logic [{network.input_width - 1}:0] spike_in",
            ");",
            f"    logic [{network.output_width - 1}:0] {spikes};",
            "    logic scnc_started = 1'b0;",
            "",
            f"    {network.name} scnc_network ({ports}, .spike_in(spike_in));",
            *(f"    {monitor} {monitor}_i ({ports});" for monitor in monitors),
            "",
            f"    always_ff @(posedge {clock}) scnc_started <= 1'b1;",
            f"    always_comb if (!scnc_started) assume (!{reset});",
            "",
            f"    always_ff @(posedge {clock}) begin",
            f"        if ({reset} && {valid}) begin",
            *(
                f"            c_output{output}_spikes: cover ({spikes}[{output}]);"
                for output in range(network.output_width)
            ),
            "        end",
            "    end",
            "endmodule",
            "",
        ]
    )


def compile_dense_lif_fixture_rtl(network: DenseLIFNetworkSpec) -> str:
    """Compile a deterministic dense LIF fixture RTL module for formal runs.

    Every output adds up all inputs. In each valid sample its potential rises by a fixed
    weight per active input and falls by the leak, but not below its resting value of
    zero. An output spikes when its potential reaches the threshold, and starts again
    from zero. With one input and a state of one or two bits the leak takes the whole
    weight, so that network never spikes.

    Parameters
    ----------
    network : DenseLIFNetworkSpec
        Name, widths and signals of the network.

    Returns
    -------
    str
        SystemVerilog text of the module. The sum of a sample is computed wide enough
        for all inputs, whatever the width of the state.
    """
    max_index = max(network.input_width - 1, network.output_width - 1)
    drive_width = max(2, network.input_width.bit_length() + 1)
    threshold = 1 << max(0, min(network.state_width - 2, 8))
    leak = max(1, threshold // 8)
    drive_scale = max(1, threshold // max(1, network.input_width))
    largest_sum = threshold - 1 + network.input_width * drive_scale
    sum_width = max(network.state_width, largest_sum.bit_length() + 1)

    lines = [
        "// SC-NeuroCore generated dense LIF formal fixture RTL",
        "// Deterministic fixture used by sc-neurocore formal verify-network.",
        f"module {network.name} (",
        f"    input logic {network.clock_name},",
        f"    input logic {network.reset_name},",
        f"    input logic {network.timestep_name},",
        f"    input logic [{network.input_width - 1}:0] spike_in,",
        f"    output logic [{network.output_width - 1}:0] {network.output_signal}",
        ");",
        f"    localparam logic signed [{sum_width - 1}:0] SCNC_THRESHOLD = {sum_width}'sd{threshold};",
        f"    localparam logic signed [{sum_width - 1}:0] SCNC_LEAK = {sum_width}'sd{leak};",
        f"    localparam logic signed [{sum_width - 1}:0] SCNC_DRIVE_SCALE = {sum_width}'sd{drive_scale};",
        "",
        f"    logic signed [{network.state_width - 1}:0] membrane [0:{network.output_width - 1}];",
        f"    logic [{drive_width - 1}:0] dense_drive [0:{network.output_width - 1}];",
        f"    logic signed [{sum_width - 1}:0] next_membrane [0:{network.output_width - 1}];",
        "",
        "    always_comb begin",
    ]
    for output_index in range(network.output_width):
        taps = [f"spike_in[{input_index}]" for input_index in range(network.input_width)]
        lines.append(f"        dense_drive[{output_index}] = {' + '.join(taps)};")
    lines.extend(
        [
            "    end",
            "",
            f"    always_ff @(posedge {network.clock_name} or negedge {network.reset_name}) begin",
            f"        if (!{network.reset_name}) begin",
        ]
    )
    for output_index in range(network.output_width):
        lines.append(f"            membrane[{output_index}] <= '0;")
        lines.append(f"            {network.output_signal}[{output_index}] <= 1'b0;")
    lines.extend(
        [
            f"        end else if ({network.timestep_name}) begin",
        ]
    )
    for output_index in range(network.output_width):
        lines.extend(
            [
                (
                    f"            next_membrane[{output_index}] = membrane[{output_index}] "
                    f"+ ($signed({{1'b0, dense_drive[{output_index}]}}) * SCNC_DRIVE_SCALE) "
                    "- SCNC_LEAK;"
                ),
                f"            if (next_membrane[{output_index}] >= SCNC_THRESHOLD) begin",
                f"                membrane[{output_index}] <= '0;",
                f"                {network.output_signal}[{output_index}] <= 1'b1;",
                f"            end else if (next_membrane[{output_index}] < 0) begin",
                f"                membrane[{output_index}] <= '0;",
                f"                {network.output_signal}[{output_index}] <= 1'b0;",
                "            end else begin",
                f"                membrane[{output_index}] <= next_membrane[{output_index}];",
                f"                {network.output_signal}[{output_index}] <= 1'b0;",
                "            end",
            ]
        )
    lines.extend(
        [
            "        end else begin",
        ]
    )
    for output_index in range(network.output_width):
        lines.append(f"            {network.output_signal}[{output_index}] <= 1'b0;")
    lines.extend(
        [
            "        end",
            "    end",
            "endmodule",
            "",
        ]
    )
    return "\n".join(lines)


def compile_network_rate_bound_sva(
    network: DenseLIFNetworkSpec,
    rate_bound: NetworkRateBound,
) -> str:
    """Compile a network output spike-rate contract into deterministic SVA.

    The windows follow one another from the reset on, and each valid sample belongs to
    one of them, as in :func:`sc_neurocore.formal.replay_rate_bound_counterexample`.

    Parameters
    ----------
    network : DenseLIFNetworkSpec
        Network whose output is watched.
    rate_bound : NetworkRateBound
        Output, length of a window in valid samples and the most spikes in one.

    Returns
    -------
    str
        SystemVerilog text of the monitor and its ``bind`` statement.

    Raises
    ------
    ValueError
        The network has no such output.
    """
    if rate_bound.output_index >= network.output_width:
        raise ValueError("output_index must refer to an existing network output")

    module_name = _monitor_module(network, rate_bound)
    assertion_name = f"a_{rate_bound.name}"

    return "\n".join(
        [
            "// SC-NeuroCore network rate-bound SVA",
            "// Generated from a validated DenseLIFNetworkSpec and NetworkRateBound.",
            f"module {module_name} (",
            f"    input logic {network.clock_name},",
            f"    input logic {network.reset_name},",
            f"    input logic {network.timestep_name},",
            f"    input logic [{network.output_width - 1}:0] {network.output_signal}",
            ");",
            f"    parameter int unsigned SCNC_WINDOW_CYCLES = {rate_bound.window_cycles};",
            f"    parameter int unsigned SCNC_MAX_SPIKES = {rate_bound.max_spikes};",
            "",
            "    logic [$clog2(SCNC_WINDOW_CYCLES + 1)-1:0] scnc_window_count;",
            "    logic [$clog2(SCNC_MAX_SPIKES + 2)-1:0] scnc_spike_count;",
            "    logic [$clog2(SCNC_MAX_SPIKES + 2)-1:0] scnc_next_spike_count;",
            f"    wire scnc_monitored_spike = {network.output_signal}[{rate_bound.output_index}];",
            "    assign scnc_next_spike_count = scnc_spike_count + scnc_monitored_spike;",
            "",
            f"    always_ff @(posedge {network.clock_name} or negedge {network.reset_name}) begin",
            f"        if (!{network.reset_name}) begin",
            "            scnc_window_count <= '0;",
            "            scnc_spike_count <= '0;",
            f"        end else if ({network.timestep_name}) begin",
            "            if (scnc_window_count == SCNC_WINDOW_CYCLES - 1) begin",
            "                scnc_window_count <= '0;",
            "                scnc_spike_count <= '0;",
            "            end else begin",
            "                scnc_window_count <= scnc_window_count + 1'b1;",
            "                if (scnc_monitored_spike && scnc_spike_count <= SCNC_MAX_SPIKES) begin",
            "                    scnc_spike_count <= scnc_spike_count + 1'b1;",
            "                end",
            "            end",
            "        end",
            "    end",
            "",
            f"    always_ff @(posedge {network.clock_name}) begin",
            f"        if ({network.reset_name} && {network.timestep_name}) begin",
            f"            {assertion_name}: assert (scnc_next_spike_count <= SCNC_MAX_SPIKES);",
            "        end",
            "    end",
            "endmodule",
            "",
            *_bind_statement(network, module_name),
            "",
        ]
    )


def compile_network_refractory_sva(
    network: DenseLIFNetworkSpec,
    refractory: NetworkRefractoryInvariant,
) -> str:
    """Compile a network output refractory contract into deterministic SVA."""
    if refractory.output_index >= network.output_width:
        raise ValueError("output_index must refer to an existing network output")

    module_name = _monitor_module(network, refractory)
    assertion_name = f"a_{refractory.name}"

    return "\n".join(
        [
            "// SC-NeuroCore network refractory-invariant SVA",
            "// Generated from a validated DenseLIFNetworkSpec and NetworkRefractoryInvariant.",
            f"module {module_name} (",
            f"    input logic {network.clock_name},",
            f"    input logic {network.reset_name},",
            f"    input logic {network.timestep_name},",
            f"    input logic [{network.output_width - 1}:0] {network.output_signal}",
            ");",
            f"    parameter int unsigned SCNC_REFRACTORY_CYCLES = {refractory.refractory_cycles};",
            "",
            "    logic [$clog2(SCNC_REFRACTORY_CYCLES + 1)-1:0] scnc_refractory_count;",
            f"    wire scnc_monitored_spike = {network.output_signal}[{refractory.output_index}];",
            "    wire scnc_refractory_active = scnc_refractory_count != '0;",
            "",
            f"    always_ff @(posedge {network.clock_name} or negedge {network.reset_name}) begin",
            f"        if (!{network.reset_name}) begin",
            "            scnc_refractory_count <= '0;",
            f"        end else if ({network.timestep_name}) begin",
            "            if (scnc_monitored_spike) begin",
            "                scnc_refractory_count <= SCNC_REFRACTORY_CYCLES;",
            "            end else if (scnc_refractory_active) begin",
            "                scnc_refractory_count <= scnc_refractory_count - 1'b1;",
            "            end",
            "        end",
            "    end",
            "",
            f"    always_ff @(posedge {network.clock_name}) begin",
            f"        if ({network.reset_name} && {network.timestep_name} && scnc_refractory_active) begin",
            f"            {assertion_name}: assert (!scnc_monitored_spike);",
            "        end",
            "    end",
            "endmodule",
            "",
            *_bind_statement(network, module_name),
            "",
        ]
    )


def compile_network_antagonistic_exclusion_sva(
    network: DenseLIFNetworkSpec,
    exclusion: NetworkAntagonisticOutputExclusion,
) -> str:
    """Compile a mutually-exclusive output-pair contract into deterministic SVA."""
    if exclusion.output_a >= network.output_width:
        raise ValueError("output_a must refer to an existing network output")
    if exclusion.output_b >= network.output_width:
        raise ValueError("output_b must refer to an existing network output")

    module_name = _monitor_module(network, exclusion)
    assertion_name = f"a_{exclusion.name}"

    return "\n".join(
        [
            "// SC-NeuroCore network antagonistic-output exclusion SVA",
            "// Generated from a validated DenseLIFNetworkSpec and NetworkAntagonisticOutputExclusion.",
            f"module {module_name} (",
            f"    input logic {network.clock_name},",
            f"    input logic {network.reset_name},",
            f"    input logic {network.timestep_name},",
            f"    input logic [{network.output_width - 1}:0] {network.output_signal}",
            ");",
            f"    wire scnc_antagonist_a = {network.output_signal}[{exclusion.output_a}];",
            f"    wire scnc_antagonist_b = {network.output_signal}[{exclusion.output_b}];",
            "",
            f"    always_ff @(posedge {network.clock_name}) begin",
            f"        if ({network.reset_name} && {network.timestep_name}) begin",
            f"            {assertion_name}: assert (!(scnc_antagonist_a && scnc_antagonist_b));",
            "        end",
            "    end",
            "endmodule",
            "",
            *_bind_statement(network, module_name),
            "",
        ]
    )


def compile_network_temporal_separation_sva(
    network: DenseLIFNetworkSpec,
    separation: NetworkOutputTemporalSeparation,
) -> str:
    """Compile a bidirectional output temporal-separation contract into SVA."""
    if separation.output_a >= network.output_width:
        raise ValueError("output_a must refer to an existing network output")
    if separation.output_b >= network.output_width:
        raise ValueError("output_b must refer to an existing network output")

    module_name = _monitor_module(network, separation)
    assertion_name = f"a_{separation.name}"

    return "\n".join(
        [
            "// SC-NeuroCore network output temporal-separation SVA",
            "// Generated from a validated DenseLIFNetworkSpec and NetworkOutputTemporalSeparation.",
            f"module {module_name} (",
            f"    input logic {network.clock_name},",
            f"    input logic {network.reset_name},",
            f"    input logic {network.timestep_name},",
            f"    input logic [{network.output_width - 1}:0] {network.output_signal}",
            ");",
            f"    parameter int unsigned SCNC_SEPARATION_CYCLES = {separation.separation_cycles};",
            "",
            "    logic [$clog2(SCNC_SEPARATION_CYCLES + 1)-1:0] scnc_after_a_count;",
            "    logic [$clog2(SCNC_SEPARATION_CYCLES + 1)-1:0] scnc_after_b_count;",
            f"    wire scnc_temporal_a = {network.output_signal}[{separation.output_a}];",
            f"    wire scnc_temporal_b = {network.output_signal}[{separation.output_b}];",
            "    wire scnc_after_a_active = scnc_after_a_count != '0;",
            "    wire scnc_after_b_active = scnc_after_b_count != '0;",
            "",
            f"    always_ff @(posedge {network.clock_name} or negedge {network.reset_name}) begin",
            f"        if (!{network.reset_name}) begin",
            "            scnc_after_a_count <= '0;",
            "            scnc_after_b_count <= '0;",
            f"        end else if ({network.timestep_name}) begin",
            "            if (scnc_temporal_a) begin",
            "                scnc_after_a_count <= SCNC_SEPARATION_CYCLES;",
            "            end else if (scnc_after_a_active) begin",
            "                scnc_after_a_count <= scnc_after_a_count - 1'b1;",
            "            end",
            "            if (scnc_temporal_b) begin",
            "                scnc_after_b_count <= SCNC_SEPARATION_CYCLES;",
            "            end else if (scnc_after_b_active) begin",
            "                scnc_after_b_count <= scnc_after_b_count - 1'b1;",
            "            end",
            "        end",
            "    end",
            "",
            f"    always_ff @(posedge {network.clock_name}) begin",
            f"        if ({network.reset_name} && {network.timestep_name}) begin",
            f"            {assertion_name}: assert (",
            "                !(scnc_temporal_a && scnc_temporal_b)",
            "                && !(scnc_temporal_a && scnc_after_b_active)",
            "                && !(scnc_temporal_b && scnc_after_a_active)",
            "            );",
            "        end",
            "    end",
            "endmodule",
            "",
            *_bind_statement(network, module_name),
            "",
        ]
    )


def compile_network_population_coactivation_sva(
    network: DenseLIFNetworkSpec,
    population: NetworkPopulationCoactivationCap,
) -> str:
    """Compile a population-level output coactivation cap into deterministic SVA."""
    if population.max_active_outputs > network.output_width:
        raise ValueError("max_active_outputs must be less than or equal to network output_width")

    module_name = _monitor_module(network, population)
    assertion_name = f"a_{population.name}"
    count_width = max(1, network.output_width.bit_length())
    active_terms = " + ".join(
        f"{network.output_signal}[{output_index}]" for output_index in range(network.output_width)
    )

    return "\n".join(
        [
            "// SC-NeuroCore network population coactivation-cap SVA",
            "// Generated from a validated DenseLIFNetworkSpec and NetworkPopulationCoactivationCap.",
            f"module {module_name} (",
            f"    input logic {network.clock_name},",
            f"    input logic {network.reset_name},",
            f"    input logic {network.timestep_name},",
            f"    input logic [{network.output_width - 1}:0] {network.output_signal}",
            ");",
            f"    parameter int unsigned SCNC_MAX_ACTIVE_OUTPUTS = {population.max_active_outputs};",
            "",
            f"    logic [{count_width - 1}:0] scnc_active_outputs;",
            f"    assign scnc_active_outputs = {active_terms};",
            "",
            f"    always_ff @(posedge {network.clock_name}) begin",
            f"        if ({network.reset_name} && {network.timestep_name}) begin",
            f"            {assertion_name}: assert (",
            "                scnc_active_outputs <= SCNC_MAX_ACTIVE_OUTPUTS",
            "            );",
            "        end",
            "    end",
            "endmodule",
            "",
            *_bind_statement(network, module_name),
            "",
        ]
    )


def compile_network_population_silence_sva(
    network: DenseLIFNetworkSpec,
    silence: NetworkPopulationSilenceAfterCoactivation,
) -> str:
    """Compile a post-coactivation global silence contract into deterministic SVA."""
    if silence.trigger_active_outputs > network.output_width:
        raise ValueError(
            "trigger_active_outputs must be less than or equal to network output_width"
        )

    module_name = _monitor_module(network, silence)
    assertion_name = f"a_{silence.name}"
    count_width = max(1, network.output_width.bit_length())
    active_terms = " + ".join(
        f"{network.output_signal}[{output_index}]" for output_index in range(network.output_width)
    )

    return "\n".join(
        [
            "// SC-NeuroCore network population post-coactivation silence SVA",
            (
                "// Generated from a validated DenseLIFNetworkSpec and "
                "NetworkPopulationSilenceAfterCoactivation."
            ),
            f"module {module_name} (",
            f"    input logic {network.clock_name},",
            f"    input logic {network.reset_name},",
            f"    input logic {network.timestep_name},",
            f"    input logic [{network.output_width - 1}:0] {network.output_signal}",
            ");",
            (
                "    parameter int unsigned SCNC_TRIGGER_ACTIVE_OUTPUTS = "
                f"{silence.trigger_active_outputs};"
            ),
            f"    parameter int unsigned SCNC_SILENCE_CYCLES = {silence.silence_cycles};",
            "",
            f"    logic [{count_width - 1}:0] scnc_active_outputs;",
            "    logic [$clog2(SCNC_SILENCE_CYCLES + 1)-1:0] scnc_silence_count;",
            f"    assign scnc_active_outputs = {active_terms};",
            (
                "    wire scnc_coactivation_trigger = "
                "scnc_active_outputs >= SCNC_TRIGGER_ACTIVE_OUTPUTS;"
            ),
            "    wire scnc_silence_active = scnc_silence_count != '0;",
            "",
            f"    always_ff @(posedge {network.clock_name} or negedge {network.reset_name}) begin",
            f"        if (!{network.reset_name}) begin",
            "            scnc_silence_count <= '0;",
            f"        end else if ({network.timestep_name}) begin",
            "            if (scnc_coactivation_trigger) begin",
            "                scnc_silence_count <= SCNC_SILENCE_CYCLES;",
            "            end else if (scnc_silence_active) begin",
            "                scnc_silence_count <= scnc_silence_count - 1'b1;",
            "            end",
            "        end",
            "    end",
            "",
            f"    always_ff @(posedge {network.clock_name}) begin",
            (
                f"        if ({network.reset_name} && {network.timestep_name} "
                "&& scnc_silence_active) begin"
            ),
            f"            {assertion_name}: assert (scnc_active_outputs == '0);",
            "        end",
            "    end",
            "endmodule",
            "",
            *_bind_statement(network, module_name),
            "",
        ]
    )


def compile_network_population_inactivity_sva(
    network: DenseLIFNetworkSpec,
    inactivity: NetworkPopulationInactivityBound,
) -> str:
    """Compile a bounded global-output inactivity contract into deterministic SVA."""
    module_name = _monitor_module(network, inactivity)
    assertion_name = f"a_{inactivity.name}"
    count_width = max(1, network.output_width.bit_length())
    silent_width = max(1, (inactivity.max_silent_cycles + 1).bit_length())
    active_terms = " + ".join(
        f"{network.output_signal}[{output_index}]" for output_index in range(network.output_width)
    )

    return "\n".join(
        [
            "// SC-NeuroCore network population inactivity-bound SVA",
            "// Generated from a validated DenseLIFNetworkSpec and NetworkPopulationInactivityBound.",
            f"module {module_name} (",
            f"    input logic {network.clock_name},",
            f"    input logic {network.reset_name},",
            f"    input logic {network.timestep_name},",
            f"    input logic [{network.output_width - 1}:0] {network.output_signal}",
            ");",
            (
                "    parameter int unsigned SCNC_MAX_SILENT_CYCLES = "
                f"{inactivity.max_silent_cycles};"
            ),
            "",
            f"    logic [{count_width - 1}:0] scnc_active_outputs;",
            f"    logic [{silent_width - 1}:0] scnc_silent_count;",
            f"    logic [{silent_width - 1}:0] scnc_next_silent_count;",
            f"    assign scnc_active_outputs = {active_terms};",
            "    wire scnc_no_active_outputs = scnc_active_outputs == '0;",
            (
                "    assign scnc_next_silent_count = scnc_no_active_outputs "
                "? scnc_silent_count + 1'b1 : '0;"
            ),
            "",
            f"    always_ff @(posedge {network.clock_name} or negedge {network.reset_name}) begin",
            f"        if (!{network.reset_name}) begin",
            "            scnc_silent_count <= '0;",
            f"        end else if ({network.timestep_name}) begin",
            "            scnc_silent_count <= scnc_next_silent_count;",
            "        end",
            "    end",
            "",
            f"    always_ff @(posedge {network.clock_name}) begin",
            f"        if ({network.reset_name} && {network.timestep_name}) begin",
            f"            {assertion_name}: assert (",
            "                scnc_next_silent_count <= SCNC_MAX_SILENT_CYCLES",
            "            );",
            "        end",
            "    end",
            "endmodule",
            "",
            *_bind_statement(network, module_name),
            "",
        ]
    )
