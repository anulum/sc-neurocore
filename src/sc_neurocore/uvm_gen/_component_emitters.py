# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — UVM driver, monitor, scoreboard, coverage, agent and environment emitters

"""Emit deterministic UVM component source from parsed RTL contracts."""

from __future__ import annotations

import textwrap
from typing import List

from sc_neurocore.uvm_gen._config import CoverageSpec, ScoreboardConfig, SPDX_HEADER
from sc_neurocore.uvm_gen._rtl import ModulePort, RTLModule


def _in_reset(reset: ModulePort) -> str:
    """Return the expression that is true while ``reset`` is active.

    Parameters
    ----------
    reset : ModulePort
        Reset of the module under test.

    Returns
    -------
    str
        The name of the port, negated for an active-low reset.
    """
    return f"!{reset.name}" if reset.is_active_low else reset.name


def _edge(rtl: RTLModule) -> str:
    """Return the event of the next clock edge outside reset, as seen through ``vif``."""
    clock = rtl.clock_port.name if rtl.clock_port else "clk"
    running = ""
    if rtl.reset_port is not None:
        reset = rtl.reset_port
        running = f" iff {'' if reset.is_active_low else '!'}vif.{reset.name}"
    return f"@(posedge vif.{clock}{running});"


def _emit_driver(rtl: RTLModule) -> str:
    """Return the class that puts one transaction on the inputs at each clock edge.

    Parameters
    ----------
    rtl : RTLModule
        Module under test.

    Returns
    -------
    str
        SystemVerilog.
    """
    module_name = rtl.name
    drive_lines = []
    start_lines = []
    for port in rtl.input_ports:
        drive_lines.append(f"            vif.{port.name} <= txn.{port.name};")
        zero = "'{default: '0}" if port.is_array else "'0"
        start_lines.append(f"        vif.{port.name} <= {zero};")
    start_block = "\n".join(start_lines) if start_lines else "        // no input ports"
    drive_block = "\n".join(drive_lines) if drive_lines else "            // no input ports"

    return textwrap.dedent(f"""\
{SPDX_HEADER}
// SC-NeuroCore UVM — Driver for {module_name}

class {module_name}_driver extends uvm_driver #({module_name}_transaction);
    `uvm_component_utils({module_name}_driver)

    virtual {module_name}_if vif;

    function new(string name, uvm_component parent);
        super.new(name, parent);
    endfunction

    function void build_phase(uvm_phase phase);
        super.build_phase(phase);
        if (!uvm_config_db #(virtual {module_name}_if)::get(this, "", "vif", vif))
            `uvm_fatal("DRV", "No virtual interface")
    endfunction

    task run_phase(uvm_phase phase);
        {module_name}_transaction txn;
        // No input is unknown before the first transaction
{start_block}
        forever begin
            seq_item_port.get_next_item(txn);
            {_edge(rtl)}
{drive_block}
            seq_item_port.item_done();
        end
    endtask
endclass
""")


def _emit_monitor(rtl: RTLModule) -> str:
    """Return the class that reads every input and output at each clock edge outside reset.

    Parameters
    ----------
    rtl : RTLModule
        Module under test.

    Returns
    -------
    str
        SystemVerilog. The values are those before the edge takes effect.
    """
    module_name = rtl.name
    sample_in = []
    for port in rtl.input_ports:
        sample_in.append(f"            txn.{port.name} = vif.{port.name};")
    sample_out = []
    for port in rtl.output_ports:
        sample_out.append(f"            txn.{port.name} = vif.{port.name};")
    in_block = "\n".join(sample_in) if sample_in else "            // no inputs"
    out_block = "\n".join(sample_out) if sample_out else "            // no outputs"

    return textwrap.dedent(f"""\
{SPDX_HEADER}
// SC-NeuroCore UVM — Monitor for {module_name}

class {module_name}_monitor extends uvm_monitor;
    `uvm_component_utils({module_name}_monitor)

    virtual {module_name}_if vif;
    uvm_analysis_port #({module_name}_transaction) ap;

    function new(string name, uvm_component parent);
        super.new(name, parent);
    endfunction

    function void build_phase(uvm_phase phase);
        super.build_phase(phase);
        ap = new("ap", this);
        if (!uvm_config_db #(virtual {module_name}_if)::get(this, "", "vif", vif))
            `uvm_fatal("MON", "No virtual interface")
    endfunction

    task run_phase(uvm_phase phase);
        {module_name}_transaction txn;
        forever begin
            {_edge(rtl)}
            txn = {module_name}_transaction::type_id::create("mon_txn");
{in_block}
{out_block}
            ap.write(txn);
        end
    endtask
endclass
""")


def _compared(rtl: RTLModule, scoreboard: ScoreboardConfig) -> List[ModulePort]:
    """Return the outputs that are compared with a reference expression.

    Parameters
    ----------
    rtl : RTLModule
        Module under test.
    scoreboard : ScoreboardConfig
        Whether outputs are compared, and the expressions.

    Returns
    -------
    List[ModulePort]
        Output words of more than one bit; none when nothing is compared.

    Raises
    ------
    ValueError
        An output that is to be compared has no expression.
    """
    if not scoreboard.check_golden_comparison:
        return []
    ports = [port for port in rtl.output_ports if port.width > 1 and not port.is_array]
    for port in ports:
        if port.name not in scoreboard.golden_expressions:
            raise ValueError(
                "Missing golden reference expression for output "
                f"{port.name!r}; provide ScoreboardConfig.golden_expressions."
            )
    return ports


def _comparison(port: ModulePort, tolerance_bits: int) -> List[str]:
    """Return the statements that compare one output with its expected value."""
    name = port.name
    differs = f"txn.{name} !== expected_{name}"
    if tolerance_bits:
        # An unknown bit is no tolerated difference, and $countones would not count it
        both = f"txn.{name} ^ expected_{name}"
        differs = f"$isunknown({both}) || $countones({both}) > {tolerance_bits}"
    return [
        f"        expected_{name} = golden_compute_{name}(txn);",
        f"        if ({differs}) begin",
        "            mismatch_count++;",
        '            `uvm_error("SB", $sformatf(',
        f'                "MISMATCH {name}: got=%0h exp=%0h",',
        f"                txn.{name}, expected_{name}))",
        "        end",
    ]


def _emit_scoreboard(rtl: RTLModule, scoreboard: ScoreboardConfig) -> str:
    """Return the class that counts, and compares where a reference is given.

    Parameters
    ----------
    rtl : RTLModule
        Module under test.
    scoreboard : ScoreboardConfig
        What is counted and compared.

    Returns
    -------
    str
        SystemVerilog.
    """
    name = rtl.name
    words = [port for port in rtl.output_ports if port.width > 1 and not port.is_array]
    # A signed word is a number, so its share of ones is no probability
    streams = [port for port in words if scoreboard.check_probability and not port.is_signed]
    compared = _compared(rtl, scoreboard)

    members = [f"    longint unsigned ones_{port.name}, bits_{port.name};" for port in streams]
    members += [f"    logic [{port.width - 1}:0] expected_{port.name};" for port in compared]
    functions = []
    for port in compared:
        functions += [
            f"    // Bit-true reference expression for {port.name}",
            f"    function logic [{port.width - 1}:0] golden_compute_{port.name}"
            f"({name}_transaction txn);",
            f"        return {scoreboard.golden_expressions[port.name]};",
            "    endfunction",
            "",
        ]

    checks = []
    if scoreboard.check_popcount:
        checks += [
            f'        `uvm_info("SB", $sformatf("{port.name} popcount=%0d", '
            f"$countones(txn.{port.name})), UVM_MEDIUM)"
            for port in words
        ]
    if scoreboard.check_spike_timing:
        for port in rtl.output_ports:
            named = port.name.startswith("spike") or port.name.endswith("spike")
            if (port.width == 1 or named) and not port.is_array:
                checks += [
                    f"        if ($countones(txn.{port.name}) > 0) begin",
                    f"            spike_count += $countones(txn.{port.name});",
                    f'            `uvm_info("SB", $sformatf("{port.name} at %0t, spike_count=%0d", '
                    "$time, spike_count), UVM_HIGH)",
                    "        end",
                ]
    reports = []
    for port in streams:
        checks += [
            f"        ones_{port.name} += $countones(txn.{port.name});",
            f"        bits_{port.name} += {port.width};",
        ]
        reports += [
            f"        if (bits_{port.name} > 0)",
            f'            `uvm_info("SB", $sformatf("{port.name} probability=%.6f over %0d bits",',
            f"                real'(ones_{port.name}) / real'(bits_{port.name}), "
            f"bits_{port.name}), UVM_LOW)",
        ]
    for port in compared:
        checks += _comparison(port, scoreboard.tolerance_bits)

    return "\n".join(
        [
            SPDX_HEADER,
            f"// SC-NeuroCore UVM — Scoreboard for {name}",
            "",
            f"class {name}_scoreboard extends uvm_scoreboard;",
            f"    `uvm_component_utils({name}_scoreboard)",
            "",
            f"    uvm_analysis_imp #({name}_transaction, {name}_scoreboard) ap;",
            "    int transaction_count;",
            "    int mismatch_count;",
            "    int spike_count;",
            *members,
            "",
            "    function new(string name, uvm_component parent);",
            "        super.new(name, parent);",
            "    endfunction",
            "",
            "    function void build_phase(uvm_phase phase);",
            "        super.build_phase(phase);",
            '        ap = new("ap", this);',
            "    endfunction",
            "",
            *functions,
            f"    function void write({name}_transaction txn);",
            "        transaction_count++;",
            *(checks or ["        // No specific checks configured"]),
            "    endfunction",
            "",
            "    function void report_phase(uvm_phase phase);",
            '        `uvm_info("SB", $sformatf(',
            '            "Scoreboard summary: transactions=%0d mismatches=%0d spikes=%0d",',
            "            transaction_count, mismatch_count, spike_count), UVM_LOW)",
            *reports,
            "        if (mismatch_count > 0)",
            '            `uvm_error("SB", $sformatf("%0d mismatches detected", mismatch_count))',
            "    endfunction",
            "endclass",
            "",
        ]
    )


def _coverpoint(name: str, expression: str, bins: List[str]) -> List[str]:
    """Return one named coverpoint with its bins."""
    return [
        f"        {name}: coverpoint {expression} {{",
        *(f"            bins {entry};" for entry in bins),
        "        }",
    ]


def _density(port: ModulePort, bins: int) -> List[str]:
    """Return the coverpoint of the number of ones in a word."""
    return _coverpoint(
        f"{port.name}_density",
        f"$countones(txn.{port.name})",
        [f"density[{bins}] = {{[0:{port.width}]}}"],
    )


def _activity(port: ModulePort) -> List[str]:
    """Return the coverpoint of a word of zeros, a word of ones and four ranges between."""
    highest = (1 << port.width) - 2
    limit = str(highest) if port.width <= 32 else f"{port.width}'h{highest:x}"
    return _coverpoint(
        f"{port.name}_activity",
        f"$unsigned(txn.{port.name})",
        ["zero = {'0}", "full = {'1}", f"mid[4] = {{[1:{limit}]}}"],
    )


def _emit_coverage(rtl: RTLModule, coverage: CoverageSpec) -> str:
    """Return the class that measures which values the run has reached.

    Parameters
    ----------
    rtl : RTLModule
        Module under test.
    coverage : CoverageSpec
        Number of bins, and which groups of them there are.

    Returns
    -------
    str
        SystemVerilog.
    """
    name = rtl.name
    words = [port for port in rtl.input_ports if port.width > 1 and not port.is_array]
    outputs = [port for port in rtl.output_ports if port.width >= 1 and not port.is_array]
    points = []
    for port in words:
        points += _density(port, coverage.bitstream_density_bins)
    for port in outputs:
        if port.width > 1:
            points += _density(port, coverage.spike_rate_bins)
        else:
            points += _coverpoint(
                f"{port.name}_toggle", f"txn.{port.name}", ["off = {0}", "on = {1}"]
            )
    if len(words) >= 2 and coverage.scc_bins > 0:
        first, second = words[:2]
        last = min(first.width, second.width) - 1
        points.append(
            "        // Ones at the same place, which with both densities give the correlation"
        )
        points += _coverpoint(
            f"{first.name}_{second.name}_scc",
            f"$countones(txn.{first.name}[{last}:0] & txn.{second.name}[{last}:0])",
            [f"scc_bins[{coverage.scc_bins}] = {{[0:{last + 1}]}}"],
        )
    if coverage.toggle_coverage:
        for port in words:
            points += _activity(port)
    if coverage.cross_coverage:
        points += [
            f"        {word.name}_{port.name}_cross: cross {word.name}_density, "
            f"{port.name}_{'density' if port.width > 1 else 'toggle'};"
            for word in words
            for port in outputs
        ]

    return "\n".join(
        [
            SPDX_HEADER,
            f"// SC-NeuroCore UVM — Functional Coverage for {name}",
            "",
            f"class {name}_coverage extends uvm_subscriber #({name}_transaction);",
            f"    `uvm_component_utils({name}_coverage)",
            "",
            f"    real coverage_target = {coverage.target_percent};",
            "",
            f"    covergroup {name}_cg with function sample({name}_transaction txn);",
            *(points or ["        // no word and no output to cover"]),
            "    endgroup",
            "",
            "    function new(string name, uvm_component parent);",
            "        super.new(name, parent);",
            f"        {name}_cg = new();",
            "    endfunction",
            "",
            f"    function void write({name}_transaction t);",
            f"        {name}_cg.sample(t);",
            "    endfunction",
            "",
            "    function void report_phase(uvm_phase phase);",
            f"        real cov = {name}_cg.get_inst_coverage();",
            '        `uvm_info("COV", $sformatf(',
            '            "Coverage: %.1f%% (target: %.1f%%)", cov, coverage_target), UVM_LOW)',
            "        if (cov < coverage_target)",
            '            `uvm_warning("COV", $sformatf(',
            '                "Coverage %.1f%% below target %.1f%%", cov, coverage_target))',
            "    endfunction",
            "endclass",
            "",
        ]
    )


def _emit_agent(rtl: RTLModule) -> str:
    module_name = rtl.name
    return textwrap.dedent(f"""\
{SPDX_HEADER}
// SC-NeuroCore UVM — Agent for {module_name}

class {module_name}_agent extends uvm_agent;
    `uvm_component_utils({module_name}_agent)

    {module_name}_driver  drv;
    {module_name}_monitor mon;
    uvm_sequencer #({module_name}_transaction) sqr;

    function new(string name, uvm_component parent);
        super.new(name, parent);
    endfunction

    function void build_phase(uvm_phase phase);
        super.build_phase(phase);
        drv = {module_name}_driver::type_id::create("drv", this);
        mon = {module_name}_monitor::type_id::create("mon", this);
        sqr = uvm_sequencer#({module_name}_transaction)::type_id::create("sqr", this);
    endfunction

    function void connect_phase(uvm_phase phase);
        super.connect_phase(phase);
        drv.seq_item_port.connect(sqr.seq_item_export);
    endfunction
endclass
""")


def _emit_env(rtl: RTLModule) -> str:
    module_name = rtl.name
    return textwrap.dedent(f"""\
{SPDX_HEADER}
// SC-NeuroCore UVM — Environment for {module_name}

class {module_name}_env extends uvm_env;
    `uvm_component_utils({module_name}_env)

    {module_name}_agent      agt;
    {module_name}_scoreboard sb;
    {module_name}_coverage   cov;

    function new(string name, uvm_component parent);
        super.new(name, parent);
    endfunction

    function void build_phase(uvm_phase phase);
        super.build_phase(phase);
        agt = {module_name}_agent::type_id::create("agt", this);
        sb  = {module_name}_scoreboard::type_id::create("sb", this);
        cov = {module_name}_coverage::type_id::create("cov", this);
    endfunction

    function void connect_phase(uvm_phase phase);
        super.connect_phase(phase);
        agt.mon.ap.connect(sb.ap);
        agt.mon.ap.connect(cov.analysis_export);
    endfunction
endclass
""")
