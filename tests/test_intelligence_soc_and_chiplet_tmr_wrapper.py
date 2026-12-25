# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the redundancy wrapper

"""Flip bits in one of three copies of a neuron and compare the voted outputs."""

from __future__ import annotations

import itertools
import json
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from sc_neurocore.compiler.intelligence import generate_tmr_wrapper
from tests.neuron_rtl_support import needs_icarus, simulate
from tests.wrapped_neuron_support import CompiledNeuron, adapting, leaky
from tools.host_limits import time_limit

VOTERS = pytest.mark.parametrize("voter", ["majority", "median"])

_BENCH = """
module bench;
reg clk = 0, rst = 0, en = 0; reg signed [15:0] I_t = 0;
always #5 clk = !clk;
%(wires)s
wire spike, plain_spike, seu;
%(name)s_tmr dut(.clk(clk), .rst(rst), .en(en), .I_t(I_t), %(voted)s, .spike_out(spike), .seu_detected(seu));
%(name)s plain(.clk(clk), .rst(rst), .en(en), .I_t(I_t), %(plain)s, .spike_out(plain_spike));
integer wrong, alarms, spikes, trial, step, seen;
task compare;
begin
  if ({%(voted_words)s, spike} !== {%(plain_words)s, plain_spike}) wrong = wrong + 1;
  spikes = spikes + plain_spike; seen = seen | seu;
end endtask
initial begin
  wrong = 0; alarms = 0; spikes = 0;
  for (trial = 0; trial < %(trials)d; trial = trial + 1) begin
    @(negedge clk) rst = 1; @(negedge clk) rst = 0; en = 1; I_t = 16'sd%(current)d; seen = 0;
    for (step = 0; step < 20; step = step + 1) @(negedge clk) compare;
    alarms = alarms + seen; seen = 0;
    case (trial)
%(flips)s
    endcase
    #1 compare;
    for (step = 0; step < 20; step = step + 1) @(negedge clk) compare;
    if (!seen) $display("unseen %%0d", trial);
  end
  $display("%%0d %%0d %%0d", wrong, alarms, spikes);
  $finish(0);
end
endmodule
"""


def _connections(neuron: CompiledNeuron, port: str, wire: str) -> str:
    """Connect one port of every state."""
    return ", ".join(f".{state}{port}({state}{wire})" for state in neuron.ports.states)


@needs_icarus
@VOTERS
@pytest.mark.parametrize("compiled", [leaky, adapting])
def test_a_flipped_bit_in_one_copy_does_not_reach_the_outputs(
    tmp_path: Path, compiled: Callable[[], CompiledNeuron], voter: str
) -> None:
    """Every register bit of every copy is flipped in a run beside a single neuron.

    A flipped output is reported. A flipped state can vanish unseen, when the next
    step crosses the threshold in all copies and resets them.
    """
    neuron = compiled()
    states = neuron.ports.states
    bits = [
        f"{state}_{kind}[{bit}]" for state in states for kind in ("reg", "out") for bit in range(16)
    ]
    targets = [
        f"dut.inst_{copy}.{bit}" for copy, bit in itertools.product("abc", [*bits, "spike_out"])
    ]
    bench = _BENCH % {
        "name": neuron.name,
        "wires": "\n".join(f"wire signed [15:0] {state}, {state}_plain;" for state in states),
        "voted": _connections(neuron, "_voted", ""),
        "plain": _connections(neuron, "_out", "_plain"),
        "voted_words": ", ".join(states),
        "plain_words": ", ".join(f"{state}_plain" for state in states),
        "trials": len(targets),
        "current": 5 << 7,
        "flips": "\n".join(
            f"      {index}: {target} = !{target};" for index, target in enumerate(targets)
        ),
    }
    wrapper = generate_tmr_wrapper(neuron.name, state_vars=list(states), voter=voter)
    *unseen, report = simulate(tmp_path, bench, wrapper, neuron.verilog)
    wrong, alarms, spikes = map(int, report.split())
    assert (wrong, alarms) == (0, 0)
    hidden = {targets[int(line.split()[1])].split(".")[2].split("[")[0] for line in unseen}
    assert hidden <= {f"{state}_reg" for state in states}
    assert len(unseen) < len(targets) / 4
    assert spikes >= len(targets)


_WORDS = [(-5, 100, 7), (-32768, 32767, 0), (3, 3, -9), (21845, -21846, 255), (12, 12, 12)]


@needs_icarus
@VOTERS
def test_each_voter_picks_the_word_that_it_names(tmp_path: Path, voter: str) -> None:
    """The copies hold any three words while the neuron stands still."""
    trials = [order for words in _WORDS for order in itertools.permutations(words)]
    lines = [
        "    "
        + " ".join(
            f"dut.inst_{copy}.v_out = {word};" for copy, word in zip("abc", words, strict=True)
        )
        + ' #1 $display("%0d %0d", voted, seu);'
        for words in trials
    ]
    bench = """
module bench;
reg clk = 0, rst = 0; wire signed [15:0] voted; wire spike, seu;
leaky_tmr dut(.clk(clk), .rst(rst), .en(1'b0), .I_t(16'sd0), .v_voted(voted), .spike_out(spike), .seu_detected(seu));
initial begin
    #1 rst = 1; #1 rst = 0;
%s
    $finish(0);
end
endmodule
""" % "\n".join(lines)
    printed = simulate(tmp_path, bench, generate_tmr_wrapper("leaky", voter=voter), leaky().verilog)

    def vote(a: int, b: int, c: int) -> int:
        return sorted((a, b, c))[1] if voter == "median" else (a & b) | (b & c) | (a & c)

    assert [tuple(map(int, line.split())) for line in printed] == [
        (vote(*words), int(len(set(words)) > 1)) for words in trials
    ]


@needs_icarus
def test_parameter_inputs_reach_every_copy(tmp_path: Path) -> None:
    """The copies follow the resting voltage on the input of the wrapper."""
    neuron = leaky("E_L")
    bench = """
module bench;
reg clk = 0, rst = 0; reg signed [15:0] rest = -16'sd15360; wire signed [15:0] voted; wire spike, seu;
always #5 clk = !clk;
leaky_tmr dut(.clk(clk), .rst(rst), .en(1'b1), .I_t(16'sd0), .P_E_L(rest), .v_voted(voted),
  .spike_out(spike), .seu_detected(seu));
initial begin
  @(negedge clk) rst = 1; @(negedge clk) rst = 0;
  repeat (200) @(negedge clk); $display("%0d %0d", voted, seu);
  rest = -16'sd20480;
  repeat (200) @(negedge clk); $display("%0d %0d", voted, seu);
  $finish(0);
end
endmodule
"""
    wrapper = generate_tmr_wrapper(neuron.name, params=neuron.ports.parameter_widths)
    settled = [
        tuple(map(int, line.split())) for line in simulate(tmp_path, bench, wrapper, neuron.verilog)
    ]
    assert [seu for _, seu in settled] == [0, 0]
    assert [round(voltage / 256) for voltage, _ in settled] == [-60, -80]


_FOLLOWER = """
module follower(input wire clk, input wire rst, input wire en, input wire signed [15:0] I_t,
  output reg spike_out, output reg signed [15:0] v_out);
always @(posedge clk or posedge rst)
  if (rst) begin v_out <= 0; spike_out <= 0; end
  else if (en) begin v_out <= I_t; spike_out <= I_t > 16'sd100; end
endmodule
"""


def _registers(directory: Path, top: str, *sources: str) -> int:
    """Synthesise ``top`` with Yosys, flattened, and count its flip-flops.

    The logic between them needs no mapping by ABC for that.
    """
    (directory / "circuit.v").write_text("\n".join(sources), encoding="utf-8")
    subprocess.run(
        [
            "yosys",
            "-q",
            "-p",
            f"read_verilog circuit.v; synth -flatten -noabc -top {top}; write_json out.json",
        ],
        cwd=directory,
        check=True,
        timeout=time_limit(300),
    )
    modules: dict[str, Any] = json.loads((directory / "out.json").read_text(encoding="utf-8"))[
        "modules"
    ]

    def count(module: str) -> int:
        kinds = [cell["type"] for cell in modules[module]["cells"].values()]
        return sum(count(kind) if kind in modules else "DFF" in kind for kind in kinds)

    return count(top)


@pytest.mark.skipif(shutil.which("yosys") is None, reason="Yosys synthesises the copies")
def test_synthesis_keeps_three_copies(tmp_path: Path) -> None:
    """Registers that follow the inputs alone are the ones that synthesis would merge."""
    neuron = leaky()
    for name, module in ((neuron.name, neuron.verilog), ("follower", _FOLLOWER)):
        single = _registers(tmp_path, name, module)
        tripled = _registers(tmp_path, f"{name}_tmr", generate_tmr_wrapper(name), module)
        assert (single, tripled) == (17, 51)


def test_the_header_claims_no_certification() -> None:
    """The standards are named as work that remains."""
    header = generate_tmr_wrapper("leaky").split("module ")[0]
    assert "DO-254 DAL-A and IEC 61508 SIL-4 need evidence that this text does not give" in header


def test_an_unknown_voter_is_refused() -> None:
    """Any other word used to give the median voter."""
    with pytest.raises(ValueError, match="voter must be 'majority' or 'median', got 'mean'"):
        generate_tmr_wrapper("leaky", voter="mean")
