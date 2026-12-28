# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — UVM top-level, formal, simulator, and regression harness emitters

"""Emit deterministic top-level, formal, simulator, and regression artifacts."""

from __future__ import annotations

import textwrap
from typing import List

from sc_neurocore.uvm_gen._config import FormalLink, SIM_TARGETS, SPDX_HEADER
from sc_neurocore.uvm_gen._rtl import ModulePort, PortDirection, RTLModule


def _checked_outputs(rtl: RTLModule) -> List[ModulePort]:
    """Return the outputs that the generated properties can check.

    Parameters
    ----------
    rtl : RTLModule
        Module under test.

    Returns
    -------
    List[ModulePort]
        Outputs of at least one bit that are no arrays; none for a module without a clock or a
        reset, because every property is about a clock edge in reset.
    """
    if rtl.clock_port is None or rtl.reset_port is None:
        return []
    return [port for port in rtl.output_ports if port.width >= 1 and not port.is_array]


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


def _emit_top(rtl: RTLModule) -> str:
    module_name = rtl.name
    clock = rtl.clock_port
    reset = rtl.reset_port
    clock_name = clock.name if clock else "clk"
    reset_name = reset.name if reset else "rst_n"
    active = 1 if reset and not reset.is_active_low else 0

    interface_signals = []
    for port in rtl.ports:
        if not port.is_clock and not port.is_reset:
            signed = " signed" if port.is_signed else ""
            width = f" [{port.width - 1}:0]" if port.width > 1 else ""
            arr = f" [0:{port.array_size - 1}]" if port.is_array else ""
            interface_signals.append(f"    logic{signed}{width} {port.name}{arr};")
    interface_block = "\n".join(interface_signals) if interface_signals else "    logic [7:0] data;"

    dut_connections = []
    for port in rtl.ports:
        dut_connections.append(
            f"        .{port.name}({'intf.' + port.name if not port.is_clock and not port.is_reset else port.name})"
        )
    dut_block = ",\n".join(dut_connections)

    parameter_override = ""
    if rtl.params:
        parameter_values = ", ".join(f".{param.name}({param.value})" for param in rtl.params)
        parameter_override = f" #({parameter_values})"

    return textwrap.dedent(f"""\
{SPDX_HEADER}
// SC-NeuroCore UVM — Top-Level Testbench for {module_name}

`include "uvm_macros.svh"
import uvm_pkg::*;

interface {module_name}_if(input logic {clock_name});
{interface_block}
endinterface

module tb_{module_name}_top;
    logic {clock_name} = 0;
    logic {reset_name} = {active};

    always #5 {clock_name} = ~{clock_name};

    {module_name}_if intf(.{clock_name}({clock_name}));

    {module_name}{parameter_override} dut (
{dut_block}
    );

    initial begin
        uvm_config_db #(virtual {module_name}_if)::set(null, "*", "vif", intf);
        {reset_name} = {active};
        #20;
        {reset_name} = {1 - active};
    end

    class {module_name}_test extends uvm_test;
        `uvm_component_utils({module_name}_test)
        {module_name}_env env;

        function new(string name, uvm_component parent);
            super.new(name, parent);
        endfunction

        function void build_phase(uvm_phase phase);
            super.build_phase(phase);
            env = {module_name}_env::type_id::create("env", this);
        endfunction

        task run_phase(uvm_phase phase);
            {module_name}_random_seq seq;
            phase.raise_objection(this);
            seq = {module_name}_random_seq::type_id::create("seq");
            seq.start(env.agt.sqr);
            phase.drop_objection(this);
        endtask
    endclass

    initial begin
        run_test("{module_name}_test");
    end
endmodule
""")


def _emit_sby(rtl: RTLModule) -> str:
    """Return the SymbiYosys job that proves the generated properties.

    Parameters
    ----------
    rtl : RTLModule
        Module under test. Its source is expected beside the folder of the generated files.

    Returns
    -------
    str
        The job, or an empty string when the module has no output to check.
    """
    if not _checked_outputs(rtl):
        return ""
    module_name = rtl.name
    return textwrap.dedent(f"""\
[options]
mode prove
depth 25

[engines]
smtbmc

[script]
read -formal {module_name}.v
read -formal {module_name}_bind.sv
prep -top {module_name}_formal
# A proof without an assertion would pass and say nothing.
select -assert-min 1 t:$assert t:$check r:FLAVOR=assert %i %u

[files]
../{module_name}.v
{module_name}_bind.sv
""")


def _filelist(rtl: RTLModule) -> List[str]:
    module_name = rtl.name
    checked = [f"{module_name}_verify.sby", f"{module_name}_bind.sv"]
    return [
        f"{module_name}_transaction.sv",
        f"{module_name}_sequence.sv",
        f"{module_name}_driver.sv",
        f"{module_name}_monitor.sv",
        f"{module_name}_scoreboard.sv",
        f"{module_name}_coverage.sv",
        f"{module_name}_agent.sv",
        f"{module_name}_env.sv",
        f"tb_{module_name}_top.sv",
        *(checked if _checked_outputs(rtl) else ()),
    ]


def _width(port: ModulePort) -> str:
    """Return the packed range of a port with a space before it, or nothing for one bit."""
    return f" [{port.width - 1}:0]" if port.width > 1 else ""


def _held_property(port: ModulePort, clock: str, reset: ModulePort) -> str:
    """Return the property that an output keeps its value while the reset holds."""
    active = _in_reset(reset)
    return f"@(posedge {clock}) {active} && $past({active}) |=> $stable({port.name})"


def _reached_property(port: ModulePort, clock: str, reset: ModulePort) -> str:
    """Return the property that an output is not 0 at some clock edge outside reset."""
    running = reset.name if reset.is_active_low else f"!{reset.name}"
    return f"@(posedge {clock}) {running} && {port.name} != 0"


def _simulator_checks(outputs: List[ModulePort], clock: str, reset: ModulePort) -> List[str]:
    """Return the concurrent properties that a simulator runs."""
    running = reset.name if reset.is_active_low else f"!{reset.name}"
    lines = []
    for port in outputs:
        lines += [
            f"    a_{port.name}_held: assert property({_held_property(port, clock, reset)});",
            f"    a_{port.name}_known: assert property("
            f"@(posedge {clock}) {running} |-> !$isunknown({port.name}));",
            f"    c_{port.name}_nonzero: cover property({_reached_property(port, clock, reset)});",
        ]
    return lines


def _yosys_checks(outputs: List[ModulePort], clock: str, reset: ModulePort) -> List[str]:
    """Return the first of these properties as immediate assertions, which Yosys reads."""
    return [
        "    // Whether the reset was active at the last clock edge and at the one before.",
        "    reg [1:0] in_reset = 2'b00;",
        f"    always @(posedge {clock}) begin",
        f"        in_reset <= {{in_reset[0], {_in_reset(reset)}}};",
        *(
            f"        if (&in_reset) a_{port.name}_held: assert ({port.name} == $past({port.name}));"
            for port in outputs
        ),
        "    end",
    ]


def _emit_bind(rtl: RTLModule) -> str:
    """Return the properties of the outputs and what attaches them to the module.

    An output keeps its value while the reset holds, whatever that value is. A simulator also
    checks that no output is unknown outside reset. For Yosys, which attaches nothing with
    ``bind``, a module holds the design and the properties.

    Parameters
    ----------
    rtl : RTLModule
        Module under test.

    Returns
    -------
    str
        SystemVerilog, or an empty string when the module has no output to check.
    """
    outputs = _checked_outputs(rtl)
    clock, reset = rtl.clock_port, rtl.reset_port
    if not outputs or clock is None or reset is None:
        return ""
    module_name = rtl.name
    watched = [clock, reset, *outputs]
    declared = ",\n".join(f"    input logic{_width(port)} {port.name}" for port in watched)
    checks = f"{module_name}_assertions checks (" + ", ".join(
        f".{port.name}({port.name})" for port in watched
    )
    inputs = [port for port in rtl.ports if port.direction is not PortDirection.OUTPUT]
    free = ",\n".join(
        f"    {port.direction.value} wire{' signed' if port.is_signed else ''}{_width(port)} "
        f"{port.name}{f' [0:{port.array_size - 1}]' if port.is_array else ''}"
        for port in inputs
    )
    lines = [
        SPDX_HEADER,
        f"// SC-NeuroCore UVM — Properties of the outputs of {module_name}",
        "",
        f"module {module_name}_assertions (",
        declared,
        ");",
        "`ifdef YOSYS",
        *_yosys_checks(outputs, clock.name, reset),
        "`else",
        *_simulator_checks(outputs, clock.name, reset),
        "`endif",
        "endmodule",
        "",
        "`ifdef YOSYS",
        "// Yosys attaches no module with bind, so this one holds the design and its properties.",
        f"module {module_name}_formal (",
        free,
        ");",
        *(f"    wire{_width(port)} {port.name};" for port in outputs),
        f"    {module_name} dut ("
        + ", ".join(f".{port.name}({port.name})" for port in [*inputs, *outputs])
        + ");",
        f"    {checks});",
        "endmodule",
        "`else",
        f"bind {module_name} {checks});",
        "`endif",
    ]
    return "\n".join(lines) + "\n"


def _emit_makefile(rtl: RTLModule, sim: str = "vcs") -> str:
    module_name = rtl.name
    target = SIM_TARGETS.get(sim, SIM_TARGETS["vcs"])
    filelist = f"{module_name}.f"
    compile_command = target.compile_cmd.format(flist=filelist, module=module_name)
    run_command = target.run_cmd.format(test=f"{module_name}_test", module=module_name)
    coverage_command = target.coverage_cmd

    return textwrap.dedent(f"""\
# SC-NeuroCore UVM — Makefile for {module_name} ({target.name})
# Auto-generated by UVM Generator

MODULE = {module_name}
FLIST  = {filelist}

.PHONY: compile sim coverage clean regression

compile:
\t{compile_command}

sim: compile
\t{run_command}

coverage:
\t{coverage_command}

clean:
\trm -rf simv simv.daidir csrc *.vdb *.log work *.ucdb

regression:
\t@echo "Running regression..."
\t$(MAKE) sim
\t$(MAKE) coverage
\t@echo "Regression complete."
""")


def _emit_regression_list(rtl: RTLModule) -> str:
    module_name = rtl.name
    lines = [
        f"# SC-NeuroCore UVM — Regression test list for {module_name}",
        "# Auto-generated by UVM Generator",
        "",
        "# test_name : sequence : iterations",
        f"{module_name}_random   : {module_name}_random_seq  : 1000",
        f"{module_name}_corner   : {module_name}_corner_seq  : 1",
        f"{module_name}_lfsr     : {module_name}_lfsr_seq    : 256",
    ]
    return "\n".join(lines) + "\n"


def _generate_formal_links(rtl: RTLModule) -> List[FormalLink]:
    clock, reset = rtl.clock_port, rtl.reset_port
    if clock is None or reset is None:
        return []
    return [
        FormalLink(
            property_name=f"{port.name}_reset_check",
            sby_module=f"{rtl.name}_formal",
            assertion_sv=(
                f"property p_{port.name}_rst;\n"
                f"    {_held_property(port, clock.name, reset)};\n"
                f"endproperty\n"
                f"assert property(p_{port.name}_rst);"
            ),
            cover_sv=f"cover property({_reached_property(port, clock.name, reset)});",
        )
        for port in _checked_outputs(rtl)
        if port.width == 1
    ]
