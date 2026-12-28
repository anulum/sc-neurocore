# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestVerilogGenerator from former test_model_zoo.py

"""Simulate the circuit of every built-in plugin and compare it with the plugin."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from sc_neurocore.compiler.equation_compiler import compile_to_verilog
from sc_neurocore.compiler.verilog_compiler_config import Q88
from sc_neurocore.model_zoo.model_zoo import (
    AdExPlugin,
    HodgkinHuxleyPlugin,
    IzhikevichPlugin,
    LIFPlugin,
    NeuronPlugin,
    PluginMeta,
    VerilogGenerator,
)
from sc_neurocore.model_zoo.neuron_equations import NeuronEquations
from tests.neuron_plugin_support import DecayPlugin
from tests.neuron_rtl_support import needs_icarus, simulate
from tools.host_limits import time_limit

_BUILTINS: list[NeuronPlugin] = [
    LIFPlugin(),
    IzhikevichPlugin(),
    AdExPlugin(),
    HodgkinHuxleyPlugin(),
]


@dataclass(frozen=True)
class _Case:
    """A format, currents in units of the plugin and what the circuit has to reach."""

    plugin: NeuronPlugin
    integer_bits: int
    frac_bits: int
    levels: tuple[float, ...]
    clocks: int
    latest: int
    error: float


_CASES = [
    pytest.param(_Case(LIFPlugin(), 8, 8, (2e-9, 0.0, 5e-9), 300, 0, 0.05), id="LIF-Q8.8"),
    pytest.param(_Case(LIFPlugin(), 16, 16, (2e-9, 0.0, 5e-9), 300, 0, 1e-3), id="LIF-Q16.16"),
    pytest.param(
        _Case(IzhikevichPlugin(), 10, 20, (10.0, 0.0, 40.0), 400, 0, 0.01), id="Izhikevich-Q10.20"
    ),
    pytest.param(_Case(AdExPlugin(), 12, 28, (1.0, 0.0, 3.0), 900, 0, 0.01), id="AdEx-Q12.28"),
    pytest.param(
        _Case(HodgkinHuxleyPlugin(), 10, 16, (10.0, 40.0), 500, 3, 0.3), id="Hodgkin-Huxley-Q10.16"
    ),
]


def _stated(plugin: NeuronPlugin) -> NeuronEquations:
    """Return the equations, which every built-in plugin has."""
    equations = plugin.equations()
    assert equations is not None
    return equations


def _trace(case: _Case) -> np.ndarray:
    """Hold every level for the same number of clocks."""
    return np.repeat(case.levels, case.clocks)


def _circuit(
    directory: Path, verilog: str, case: _Case, integer_bits: int
) -> tuple[list[int], np.ndarray]:
    """Clock the module through the trace and return its spikes and voltages."""
    equations, trace = _stated(case.plugin), _trace(case)
    width = integer_bits + case.frac_bits
    words = [round(current * equations.scale("I") * 2**case.frac_bits) for current in trace]
    (directory / "words.hex").write_text(
        "\n".join(f"{word & (1 << width) - 1:x}" for word in words), encoding="utf-8"
    )
    bench = f"""module bench;
  reg clk = 0, rst_n = 1;
  reg signed [{width - 1}:0] current = 0;
  reg [{width - 1}:0] words [0:{len(words) - 1}];
  wire spike;
  wire signed [{width - 1}:0] voltage;
  integer index;
  dut neuron(.clk(clk), .rst_n(rst_n), .I_t(current), .spike_out(spike), .V_out(voltage));
  always #5 clk = ~clk;
  initial begin
    $readmemh("words.hex", words);
    @(negedge clk) rst_n = 0;
    @(negedge clk) rst_n = 1;
    for (index = 0; index < {len(words)}; index = index + 1) begin
      current = words[index];
      @(negedge clk) $display("%0d %0d", spike, voltage);
    end
    $finish(0);
  end
endmodule
"""
    lines = [tuple(map(int, line.split())) for line in simulate(directory, bench, verilog)]
    spikes = [index for index, (spike, _) in enumerate(lines) if spike]
    voltages = np.array([voltage for _, voltage in lines]) / 2**case.frac_bits
    return spikes, voltages


def _onsets(spikes: list[int]) -> list[int]:
    """Return the first clock of every run of spikes; Hodgkin-Huxley has no reset."""
    return [index for index in spikes if index - 1 not in spikes]


def test_the_examples_of_the_page_run() -> None:
    """The page states the units of the circuit and a neuron of a reader that fires."""
    page = Path(__file__).parents[2] / "docs" / "api" / "model_zoo_v2.md"
    names: dict[str, Any] = {}
    for block in re.findall(r"^```python\n(.*?)^```$", page.read_text("utf-8"), re.M | re.S):
        exec(compile(block, page.name, "exec"), names)
    assert names["spikes"]
    assert "// One clock computes 1 ms; I in nA, V in mV\n" in names["verilog"]
    assert "input wire signed [15:0] I_t," in names["verilog"]
    assert "output reg signed [15:0] V_out" in names["verilog"]
    # From 0 mV towards 30 mV with a time constant of ten steps, 20 mV is reached in eleven.
    assert names["fired"] == list(range(10, 100, 11))


@needs_icarus
@pytest.mark.parametrize("case", _CASES)
def test_the_circuit_computes_the_simulation_of_the_plugin(tmp_path: Path, case: _Case) -> None:
    """Spikes come in the same clocks, and the voltage before the first one agrees."""
    equations = _stated(case.plugin)
    verilog = VerilogGenerator(case.integer_bits + case.frac_bits, case.frac_bits).generate(
        case.plugin, module_name="dut"
    )
    spikes, voltages = _circuit(tmp_path, verilog, case, case.integer_bits)
    expected, wanted = case.plugin.simulate(_trace(case), dt=equations.dt)
    onsets, wanted_onsets = _onsets(spikes), _onsets(wanted)
    assert len(onsets) == len(wanted_onsets) > 1
    assert max(abs(a - b) for a, b in zip(onsets, wanted_onsets, strict=True)) <= case.latest
    before = slice(0, wanted[0])
    difference = np.abs(voltages[before] - expected[before] * equations.scale("V"))
    assert difference.max() <= case.error


@needs_icarus
@pytest.mark.parametrize("case", [case for case in _CASES if "Q16" not in str(case.id)])
def test_one_integer_bit_fewer_is_refused_and_would_be_wrong(tmp_path: Path, case: _Case) -> None:
    """The stated number of bits is the least with which the circuit is right."""
    bits = case.integer_bits - 1
    assert _stated(case.plugin).integer_bits == case.integer_bits
    with pytest.raises(ValueError, match=f"at least {bits + 1} integer bits and Q{bits}"):
        VerilogGenerator(bits + case.frac_bits, case.frac_bits).generate(case.plugin)
    if isinstance(case.plugin, LIFPlugin):
        # Both negative voltages would be positive if the circuit kept the low bits.
        q = Q88(bits + case.frac_bits, case.frac_bits)
        neuron = _stated(case.plugin).neuron()
        for name, wrapped in (("V_rest", 58), ("V_reset", 53)):
            assert q.encode(neuron.parameters[name]) == wrapped << case.frac_bits
        with pytest.raises(ValueError, match="V_rest=-70.0 outside.*V_reset=-75.0 outside"):
            compile_to_verilog(
                neuron,
                "dut",
                bits + case.frac_bits,
                case.frac_bits,
                function_lowering="v2",
            )
        return
    verilog = compile_to_verilog(
        _stated(case.plugin).neuron(),
        "dut",
        bits + case.frac_bits,
        case.frac_bits,
        function_lowering="v2",
    )
    spikes, _ = _circuit(tmp_path, verilog, case, bits)
    assert spikes != case.plugin.simulate(_trace(case), dt=_stated(case.plugin).dt)[1]


@pytest.mark.skipif(shutil.which("yosys") is None, reason="Yosys synthesises the circuits")
@pytest.mark.parametrize("plugin", _BUILTINS, ids=lambda plugin: plugin.meta().name)
def test_every_circuit_is_synthesisable(tmp_path: Path, plugin: NeuronPlugin) -> None:
    """The netlist holds one register for the spike and every bit of every state."""
    (tmp_path / "dut.v").write_text(
        VerilogGenerator(32, 16).generate(plugin, module_name="dut"), encoding="utf-8"
    )
    script = "read_verilog dut.v; prep -top dut; check -assert; write_json dut.json"
    subprocess.run(["yosys", "-q", "-p", script], cwd=tmp_path, check=True, timeout=time_limit(300))
    module = json.loads((tmp_path / "dut.json").read_text(encoding="utf-8"))["modules"]["dut"]
    registers = [cell for cell in module["cells"].values() if cell["type"].endswith("dff")]
    assert registers
    ports = {name: len(port["bits"]) for name, port in module["ports"].items()}
    states = {f"{state}_out": 32 for state in plugin.meta().state_variables}
    assert ports == {"clk": 1, "rst_n": 1, "I_t": 32, "spike_out": 1, **states}


@pytest.mark.parametrize(
    ("plugin", "name", "step"),
    [
        (LIFPlugin(), "lif", "1 ms; I in nA, V in mV"),
        (IzhikevichPlugin(), "izhikevich", "0.5 ms; I in mV/ms, V in mV, u in mV/ms"),
        (AdExPlugin(), "adex", "0.125 ms; I in nA, V in mV, w in nA"),
        (HodgkinHuxleyPlugin(), "hodgkin_huxley", "0.015625 ms; I in uA/cm^2, V in mV, m in 1"),
    ],
)
def test_the_module_says_what_it_computes(plugin: NeuronPlugin, name: str, step: str) -> None:
    """Its name is that of the model, and its header gives the step and the units."""
    verilog = VerilogGenerator(32, 16).generate(plugin)
    assert f"\nmodule sc_neuron_{name} #(" in verilog
    assert f"\n// One clock computes {step}" in verilog
    # REUSE-IgnoreStart
    assert verilog.startswith("// SPDX-License-Identifier: AGPL-3.0-or-later\n")
    # REUSE-IgnoreEnd


def test_parameters_can_be_changed_where_the_module_is_used() -> None:
    """The values of the plugin are the defaults of Verilog parameters, in millivolts."""
    verilog = VerilogGenerator().generate(LIFPlugin())
    assert f"parameter signed [15:0] P_V_THRESH = 16'sd{(-55 * 256) & 0xFFFF}" in verilog


def test_another_step_reaches_the_circuit() -> None:
    """The step is given in seconds, as for the simulation."""
    verilog = VerilogGenerator().generate(LIFPlugin(), dt=2.5e-4)
    assert "One clock computes 0.25 ms;" in verilog
    with pytest.raises(ValueError, match="at most 1.5625e-05 s"):
        VerilogGenerator(32, 16).generate(HodgkinHuxleyPlugin(), dt=1e-3)


class _TwoLines(LIFPlugin):
    """A plugin of a user whose description has a line break."""

    def meta(self) -> PluginMeta:
        """Return a description that would leave a comment of one line."""
        return PluginMeta("My LIF 2", "0.1", "A user", "first line\nendmodule // second line")


def test_words_of_a_plugin_stay_in_the_comment() -> None:
    """Neither a line break nor a blank in the metadata reaches the module."""
    verilog = VerilogGenerator().generate(_TwoLines())
    assert "// My LIF 2 0.1: first line endmodule // second line\n" in verilog
    assert "\nmodule sc_neuron_my_lif_2 #(" in verilog


def test_a_plugin_without_equations_is_refused_by_name() -> None:
    """It can be simulated, but there is nothing to compile."""
    plugin = DecayPlugin()
    assert plugin.simulate(np.full(50, 0.1))[1]
    with pytest.raises(ValueError, match="plugin 'Decay' states no equations"):
        VerilogGenerator().generate(plugin)
