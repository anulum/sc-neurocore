# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the timing constraints

"""Constraints name the ports of the module they are written for."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Literal, cast

import pytest

from sc_neurocore.compiler.deployment import generate_constraints
from sc_neurocore.compiler.equation_compiler import compile_to_verilog
from sc_neurocore.compiler.neuron_ports import neuron_ports
from sc_neurocore.hdl_gen.bus_interface import generate_bus_wrapper
from sc_neurocore.neurons.equation_builder import EquationNeuron, from_equations
from tools.host_limits import time_limit

Format = Literal["xdc", "sdc"]
BOTH = pytest.mark.parametrize("format", ["xdc", "sdc"])
TARGET = re.compile(r"^(set_\w+)(?: -clock (\S+))?(?: -from)? ?([\d.]*) ?\[get_ports (.+)\]$", re.M)

HEADER = """module top(
    input wire clk, rst, // the clock, and a reset
    input wire signed [7:0] a, b, /* two
    words */ input wire strobe,
    output reg [3:0] sum, output wire done
); endmodule"""


def _neuron() -> EquationNeuron:
    """Build a leaky neuron with a parameter for a register."""
    return from_equations(
        "dv/dt = -(v - E_L)/tau_m + I/C",
        threshold="v > -50",
        reset="v = -65",
        params={"E_L": -65, "tau_m": 10, "C": 1},
        init={"v": -65},
    )


def _tops() -> dict[str, tuple[str, str, str]]:
    """Write every kind of top module; return source, clock and reset by its name."""
    ports = neuron_ports(_neuron(), param_ports=("E_L",))
    driven = compile_to_verilog(
        _neuron(), module_name="driven", control_ports=True, param_ports=("E_L",)
    )
    axi = generate_bus_wrapper("driven", ports.parameter_widths, bus="axi_lite")
    wishbone = generate_bus_wrapper("driven", ports.parameter_widths, bus="wishbone")
    return {
        "plain": (compile_to_verilog(_neuron(), module_name="plain"), "clk", "rst_n"),
        "driven": (driven, "clk", "rst"),
        "driven_axi_lite": (axi + driven, "S_AXI_ACLK", "S_AXI_ARESETN"),
        "driven_wb": (wishbone + driven, "wb_clk_i", "wb_rst_i"),
    }


def _named(text: str) -> dict[str, list[str]]:
    """Return the port names by command, with ``[*]`` for a bus."""
    named: dict[str, list[str]] = {}
    for command, _, _, port in TARGET.findall(text):
        named.setdefault(command, []).append(port.strip("{}"))
    return named


@pytest.mark.skipif(shutil.which("yosys") is None, reason="Yosys reads the ports of the top")
@BOTH
@pytest.mark.parametrize("top", ["plain", "driven", "driven_axi_lite", "driven_wb"])
def test_every_port_of_the_elaborated_top_is_constrained_once(
    tmp_path: Path, top: str, format: Format
) -> None:
    """The names and widths come from Yosys, which elaborates the same source."""
    source, clock, reset = _tops()[top]
    (tmp_path / "top.v").write_text(source, encoding="utf-8")
    subprocess.run(
        [
            "yosys",
            "-q",
            "-p",
            f"read_verilog top.v; hierarchy -top {top}; proc; write_json top.json",
        ],
        cwd=tmp_path,
        check=True,
        timeout=time_limit(120),
    )
    ports = json.loads((tmp_path / "top.json").read_text(encoding="utf-8"))["modules"][top]["ports"]
    expected: dict[str, list[str]] = {"input": [], "output": []}
    for name, port in ports.items():
        expected[port["direction"]].append(f"{name}[*]" if len(port["bits"]) > 1 else name)
    expected["input"].remove(clock)

    text = generate_constraints(
        top, format=format, clock_port=clock, reset_port=reset, verilog=source
    )
    named = _named(text)
    assert sorted(named["set_input_delay"]) == sorted(expected["input"])
    assert sorted(named["set_output_delay"]) == sorted(expected["output"])
    assert named["set_false_path"] == [reset]
    assert f"create_clock -period 10.000 -name {clock} [get_ports {clock}]\n" in text


@BOTH
def test_a_shared_declaration_and_comments_are_read(format: Format) -> None:
    """Names after a comma take the direction and the width of their declaration."""
    named = _named(generate_constraints("top", format=format, verilog=HEADER))
    assert named == {
        "set_input_delay": ["rst", "a[*]", "b[*]", "strobe"],
        "set_output_delay": ["sum[*]", "done"],
        "set_false_path": ["rst"],
    }


@BOTH
def test_without_a_source_the_ports_of_a_driven_neuron_are_named(format: Format) -> None:
    """The names are inputs and outputs of a module with control ports."""
    named = _named(generate_constraints("driven", format=format))
    assert named == {
        "set_input_delay": ["rst", "I_t[*]", "en"],
        "set_output_delay": ["spike_out"],
        "set_false_path": ["rst"],
    }
    source = _tops()["driven"][0]
    whole = _named(generate_constraints("driven", format=format, verilog=source))
    assert set(named["set_input_delay"]) <= set(whole["set_input_delay"])
    assert set(named["set_output_delay"]) <= set(whole["set_output_delay"])


@BOTH
@pytest.mark.parametrize(
    ("frequency", "period", "delay"),
    [(100, "10.000", "2.000"), (450, "2.222", "0.444"), (0.5, "2000.000", "400.000")],
)
def test_the_delays_are_a_fifth_of_the_period(
    format: Format, frequency: float, period: str, delay: str
) -> None:
    """Every delay refers to the clock that the text defines."""
    text = generate_constraints(
        "top", format=format, target_freq_mhz=frequency, clock_port="osc", reset_port="clear"
    )
    assert f"create_clock -period {period} -name osc [get_ports osc]\n" in text
    delays = [entry for entry in TARGET.findall(text) if entry[0] != "set_false_path"]
    assert len(delays) == 4
    assert {(clock, value) for _, clock, value, _ in delays} == {("osc", delay)}


def test_only_the_vivado_text_carries_the_cell_patterns_of_vivado() -> None:
    """The hint on pipelined multipliers uses ``-hier``, which is an option of Vivado."""
    assert "-hier" in generate_constraints("top", format="xdc")
    assert "-hier" not in generate_constraints("top", format="sdc")


@pytest.mark.parametrize("frequency", [0.0, -100.0, float("inf"), float("nan")])
def test_a_frequency_without_a_period_is_refused(frequency: float) -> None:
    """A clock needs a period that is a number above zero."""
    with pytest.raises(ValueError, match="target_freq_mhz must be a finite number above zero"):
        generate_constraints("top", target_freq_mhz=frequency)


@pytest.mark.parametrize("name", ["XDC", "ucf", ""])
def test_an_unknown_format_is_refused(name: str) -> None:
    """Text of another format would be read by the wrong tool."""
    with pytest.raises(ValueError, match="format must be 'xdc' or 'sdc'"):
        generate_constraints("top", format=cast(Format, name))


@pytest.mark.parametrize(
    ("clock", "reset", "message"),
    [
        ("clock", "rst", "clock_port 'clock' is not an input of module 'top'"),
        ("clk", "rst_n", "reset_port 'rst_n' is not an input of module 'top'"),
        ("done", "rst", "which has the inputs clk, rst, a, b, strobe"),
    ],
)
def test_a_clock_or_reset_that_the_module_lacks_is_refused(
    clock: str, reset: str, message: str
) -> None:
    """The message names the inputs that exist."""
    with pytest.raises(ValueError, match=re.escape(message)):
        generate_constraints("top", clock_port=clock, reset_port=reset, verilog=HEADER)


def test_a_source_without_the_module_or_with_a_two_way_port_is_refused() -> None:
    """A header that cannot be read whole gives no constraints."""
    with pytest.raises(ValueError, match="module 'other' not found"):
        generate_constraints("other", verilog=HEADER)
    with pytest.raises(ValueError, match="module 'top' not found"):
        generate_constraints("top", verilog="")
    with pytest.raises(ValueError, match="unsupported ANSI port 'clk'"):
        generate_constraints("m", verilog="module m(clk, rst); input clk; input rst; endmodule")
    with pytest.raises(ValueError, match="unsupported ANSI port 'inout pad'"):
        generate_constraints("m", verilog="module m(input clk, input rst, inout pad); endmodule")
    with pytest.raises(ValueError, match="which has the inputs none"):
        generate_constraints("m", verilog="module m(output done); endmodule")
