# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of how the files of a generated UVM bench fit together

"""Follow the names from the Makefile to the files and from the list of tests to the classes."""

from __future__ import annotations

import re

from sc_neurocore.uvm_gen import RTLModule, StimulusConfig, UVMGenerator

CELL = RTLModule.from_verilog_source(
    "module cell_(input wire clk, input wire rst, input wire [7:0] a, inout wire pad,"
    " output reg [7:0] y); endmodule"
)
GATES = RTLModule.from_verilog_source("module gates(input wire a, output wire y); endmodule")


def test_the_simulator_reads_each_class_once_through_the_top_file() -> None:
    """The list names the module, the top file and the properties; the top file the classes."""
    files = UVMGenerator().generate(CELL).to_dict()
    read = [line for line in files["cell_.f"].splitlines() if not line.startswith("//")]
    assert read == ["+incdir+.", "../cell_.v", "tb_cell__top.sv", "cell__bind.sv"]
    included = re.findall(r'^    `include "(.*)"$', files["tb_cell__top.sv"], re.MULTILINE)
    assert sorted([*included, *read[2:]]) == sorted(name for name in files if name.endswith(".sv"))


def test_every_class_is_defined_before_its_first_use() -> None:
    """A class of the package names only classes above it."""
    files = UVMGenerator().generate(CELL).to_dict()
    top = files["tb_cell__top.sv"]
    text = re.sub(r'`include "(cell_.*)"', lambda found: files[found[1]], top)
    defined: set[str] = set()
    names = set(re.findall(r"class (cell_\w+)", text))
    for line in text.splitlines():
        found = re.match(r"\s*class (cell_\w+)", line)
        if found:
            defined.add(found[1])
        code = line.split("//")[0]
        assert not (set(re.findall(r"cell_\w+", code)) & names) - defined, line
    assert defined == names


def test_every_listed_test_is_a_class_and_sends_as_many_transactions() -> None:
    """The list, the Makefile and the classes name the same tests."""
    bench = UVMGenerator(stimulus=StimulusConfig(num_transactions=42)).generate(CELL)
    rows = [
        [field.strip() for field in line.split(":")]
        for line in bench.regression_list.splitlines()
        if line and not line.startswith("#")
    ]
    assert rows == [
        ["cell__random", "cell__random_seq", "42"],
        ["cell__corner", "cell__corner_seq", "2"],
        ["cell__lfsr", "cell__lfsr_seq", "256"],
    ]
    for test, sequence, _ in rows:
        assert f"class {test} extends cell__test;" in bench.top_sv
        assert f"class {sequence} extends uvm_sequence" in bench.sequence_sv
    assert "TESTS  = cell__random cell__corner cell__lfsr\n" in bench.makefile
    assert "+UVM_TESTNAME=$$test" in bench.makefile


def test_driver_and_monitor_wait_for_the_end_of_the_reset() -> None:
    """Neither a transaction nor a sample is lost in a reset, whichever level it has."""
    bench = UVMGenerator().generate(CELL)
    for text in (bench.driver_sv, bench.monitor_sv):
        assert "@(posedge vif.clk iff !vif.rst);" in text
    assert "        vif.a <= '0;\n        forever begin" in bench.driver_sv
    assert "interface cell__if(input logic clk, input logic rst);" in bench.top_sv
    low = RTLModule.from_verilog_source(
        "module low(input wire clk, input wire rst_n, output reg y); endmodule"
    )
    assert "@(posedge vif.clk iff vif.rst_n);" in UVMGenerator().generate(low).driver_sv


def test_a_module_without_a_clock_gets_one_for_the_bench_alone() -> None:
    """The bench drives at the edges of its own clock, which the module does not see."""
    bench = UVMGenerator().generate(GATES)
    assert "interface gates_if(input logic clk);" in bench.top_sv
    assert "@(posedge vif.clk);" in bench.driver_sv
    dut = bench.top_sv[bench.top_sv.index("    gates dut (") :]
    assert dut[: dut.index(");")].split() == ["gates", "dut", "(", ".a(intf.a),", ".y(intf.y)"]
    assert "rst" not in bench.top_sv


def test_a_port_that_both_sides_drive_is_a_net() -> None:
    """A variable of the interface could not be joined to an inout port."""
    assert "    wire pad;\n" in UVMGenerator().generate(CELL).top_sv
