# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — UVM top-level, formal, simulator, and regression harness emitters

"""Emit deterministic top-level, formal, simulator, and regression artifacts."""

from __future__ import annotations

import textwrap
from typing import Dict, List

from sc_neurocore.uvm_gen._component_emitters import _in_reset
from sc_neurocore.uvm_gen._config import FormalLink, SIM_TARGETS, SPDX_HEADER, StimulusConfig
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


def _runs(stimulus: StimulusConfig) -> Dict[str, int]:
    """Return the tests of a bench with the number of transactions each one sends."""
    corner = {"corner": 2} if stimulus.enable_corner_cases else {}
    return {"random": stimulus.num_transactions, **corner, "lfsr": 256}


def _interface(rtl: RTLModule) -> List[str]:
    """Return the interface between the bench and the module, with its clock and its reset."""
    timing = [port for port in (rtl.clock_port, rtl.reset_port) if port is not None]
    heads = [f"input logic {port.name}" for port in timing] or ["input logic clk"]
    signals = []
    for port in rtl.ports:
        if port.is_clock or port.is_reset:
            continue
        signed = " signed" if port.is_signed else ""
        array = f" [0:{port.array_size - 1}]" if port.is_array else ""
        # A port that both sides drive needs a net
        kind = "wire" if port.direction is PortDirection.INOUT else "logic"
        signals.append(f"    {kind}{signed}{_width(port)} {port.name}{array};")
    return [
        f"interface {rtl.name}_if({', '.join(heads)});",
        *(signals or ["    // no signal beside the clock and the reset"]),
        "endinterface",
    ]


def _tests(rtl: RTLModule, stimulus: StimulusConfig) -> List[str]:
    """Return the test class that starts the random sequence, and one class for each test."""
    name = rtl.name
    clock = rtl.clock_port.name if rtl.clock_port else "clk"
    lines = [
        f"    class {name}_test extends uvm_test;",
        f"        `uvm_component_utils({name}_test)",
        f"        {name}_env env;",
        "",
        "        function new(string name, uvm_component parent);",
        "            super.new(name, parent);",
        "        endfunction",
        "",
        "        function void build_phase(uvm_phase phase);",
        "            super.build_phase(phase);",
        f'            env = {name}_env::type_id::create("env", this);',
        "        endfunction",
        "",
        "        virtual task send();",
        f"            {name}_random_seq seq;",
        f'            seq = {name}_random_seq::type_id::create("seq");',
        "            seq.start(env.agt.sqr);",
        "        endtask",
        "",
        "        task run_phase(uvm_phase phase);",
        "            phase.raise_objection(this);",
        "            send();",
        "            // The monitor reads the last transaction and its outputs at the next edges",
        f"            repeat (2) @(posedge env.agt.drv.vif.{clock});",
        "            phase.drop_objection(this);",
        "        endtask",
        "    endclass",
        "",
    ]
    for kind in _runs(stimulus):
        lines += [
            f"    class {name}_{kind} extends {name}_test;",
            f"        `uvm_component_utils({name}_{kind})",
            "",
            "        function new(string name, uvm_component parent);",
            "            super.new(name, parent);",
            "        endfunction",
        ]
        if kind != "random":
            lines += [
                "",
                "        task send();",
                f"            {name}_{kind}_seq seq;",
                f'            seq = {name}_{kind}_seq::type_id::create("seq");',
                "            if (!seq.randomize())",
                '                `uvm_fatal("TEST", "Randomization failed")',
                "            seq.start(env.agt.sqr);",
                "        endtask",
            ]
        lines += ["    endclass", ""]
    return lines


def _emit_top(rtl: RTLModule, stimulus: StimulusConfig) -> str:
    """Return the interface, the package of all classes and the module that joins them.

    Parameters
    ----------
    rtl : RTLModule
        Module under test.
    stimulus : StimulusConfig
        Which tests there are.

    Returns
    -------
    str
        SystemVerilog. It includes the files of the classes, so a simulator reads this file,
        the module under test and the file of its properties.
    """
    name = rtl.name
    clock, reset = rtl.clock_port, rtl.reset_port
    clock_name = clock.name if clock else "clk"
    parts = ["transaction", "sequence", "driver", "monitor", "scoreboard", "coverage", "agent"]
    signals = [f"    logic {clock_name} = 0;"]
    bound = [f".{clock_name}({clock_name})"]
    release = []
    if reset is not None:
        active = 0 if reset.is_active_low else 1
        signals.append(f"    logic {reset.name} = {active};")
        bound.append(f".{reset.name}({reset.name})")
        # Between two rising edges, so that no register sees the reset change at its clock edge
        release = [
            "",
            "    initial begin",
            f"        repeat (3) @(negedge {clock_name});",
            f"        {reset.name} = {1 - active};",
            "    end",
        ]
    override = ""
    if rtl.params:
        values = ", ".join(f".{param.name}({param.value})" for param in rtl.params)
        override = f" #({values})"
    connections = [
        f"        .{port.name}({port.name if port.is_clock or port.is_reset else 'intf.' + port.name})"
        for port in rtl.ports
    ]
    return "\n".join(
        [
            SPDX_HEADER,
            f"// SC-NeuroCore UVM — Top-Level Testbench for {name}",
            "",
            "`timescale 1ns/1ps",
            '`include "uvm_macros.svh"',
            "",
            *_interface(rtl),
            "",
            f"package {name}_uvm_pkg;",
            "    import uvm_pkg::*;",
            *(f'    `include "{name}_{part}.sv"' for part in [*parts, "env"]),
            "",
            *_tests(rtl, stimulus),
            "endpackage",
            "",
            f"module tb_{name}_top;",
            "    import uvm_pkg::*;",
            f"    import {name}_uvm_pkg::*;",
            "",
            *signals,
            "",
            f"    always #5 {clock_name} = ~{clock_name};",
            *release,
            "",
            f"    {name}_if intf({', '.join(bound)});",
            "",
            f"    {name}{override} dut (",
            ",\n".join(connections),
            "    );",
            "",
            "    initial begin",
            f'        uvm_config_db #(virtual {name}_if)::set(null, "*", "vif", intf);',
            f'        run_test("{name}_test");',
            "    end",
            "endmodule",
            "",
        ]
    )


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


def _emit_makefile(rtl: RTLModule, stimulus: StimulusConfig, sim: str) -> str:
    """Return the Makefile that compiles the bench and runs its tests.

    Parameters
    ----------
    rtl : RTLModule
        Module under test.
    stimulus : StimulusConfig
        Which tests the target ``regression`` runs.
    sim : str
        Name of the simulator in ``SIM_TARGETS``.

    Returns
    -------
    str
        The Makefile.
    """
    name = rtl.name
    target = SIM_TARGETS[sim]
    filelist = f"{name}.f"
    return "\n".join(
        [
            f"# SC-NeuroCore UVM — Makefile for {name} ({target.name})",
            "# Auto-generated by UVM Generator",
            "",
            f"MODULE = {name}",
            f"FLIST  = {filelist}",
            f"TEST   = {name}_test",
            f"TESTS  = {' '.join(f'{name}_{kind}' for kind in _runs(stimulus))}",
            "",
            ".PHONY: compile sim coverage clean regression",
            "",
            "compile:",
            "\t" + target.compile_cmd.format(flist=filelist, module=name),
            "",
            "sim: compile",
            "\t" + target.run_cmd.format(test="$(TEST)", module=name),
            "",
            "coverage:",
            "\t" + target.coverage_cmd,
            "",
            "clean:",
            "\trm -rf simv simv.daidir csrc *.vdb *.log work *.ucdb obj_dir *.dat",
            "",
            "regression: compile",
            "\t@set -e; for test in $(TESTS); do "
            + target.run_cmd.format(test="$$test", module=name)
            + "; done",
            "\t$(MAKE) coverage",
            "",
        ]
    )


def _emit_regression_list(rtl: RTLModule, stimulus: StimulusConfig) -> str:
    """Return the tests of the bench with the sequence and the transactions of each.

    Parameters
    ----------
    rtl : RTLModule
        Module under test.
    stimulus : StimulusConfig
        Number of random transactions and whether there are corner cases.

    Returns
    -------
    str
        One test on each line.
    """
    name = rtl.name
    lines = [
        f"# SC-NeuroCore UVM — Regression test list for {name}",
        "# Auto-generated by UVM Generator",
        "",
        "# test_name : sequence : transactions",
        *(
            f"{name}_{kind:<8} : {name}_{kind + '_seq':<11} : {count}"
            for kind, count in _runs(stimulus).items()
        ),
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
