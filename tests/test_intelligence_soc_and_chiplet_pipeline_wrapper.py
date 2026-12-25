# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the pipeline wrapper

"""Send samples through a pipelined neuron and compare them with a neuron of its own."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from sc_neurocore.compiler.intelligence import generate_pipeline_wrapper
from sc_neurocore.compiler.platforms import get_profile
from sc_neurocore.compiler.static_analysis import pipeline_stages_needed
from tests.neuron_rtl_support import needs_icarus, simulate
from tests.wrapped_neuron_support import CompiledNeuron, adapting, leaky

# The direct neuron steps at the edge that accepts a sample. Its outputs wait in ``past``
# until the wrapper has to show the same.
_BENCH = """
module bench;
reg clk = 0, rst = 0, en = 0, valid_in = 0; reg signed [15:0] I_t = 0, extra = -16'sd16640;
always #5 clk = !clk;
%(wires)s
wire spike, direct_spike, valid_out; wire [%(bits)d:0] latency;
%(name)s_pipe dut(.clk(clk), .rst(rst), .en(en), .valid_in(valid_in), .I_t(I_t), %(extra)s %(piped)s,
  .spike_out(spike), .valid_out(valid_out), .latency(latency));
%(name)s direct(.clk(clk), .rst(rst), .en(en && valid_in), .I_t(I_t), %(extra)s %(direct)s,
  .spike_out(direct_spike));
reg [%(top)d:0] past [0:15];
integer seed = 11, wrong = 0, samples = 0, spikes = 0, paused = 0, clocks, i;
reg accepted = 0;
always @(posedge clk) begin
  accepted = en && valid_in && !rst;
  #1 en = $random(seed) %% 4 != 0; valid_in = $random(seed) %% 3 != 0;
  I_t = ($random(seed) & 4095) + 256; extra = -16'sd16640 + ($random(seed) & 511);
end
always @(negedge clk) begin
  for (i = 15; i > 0; i = i - 1) past[i] = past[i - 1];
  past[0] = {accepted, direct_spike, %(direct_words)s};
  if (rst) begin
    if ({valid_out, spike} !== 2'b00) wrong = wrong + 1;
    for (i = 0; i < 16; i = i + 1) past[i] = 0;
  end else begin
    if ({valid_out, spike} !== past[latency - 1][%(top)d -: 2]) wrong = wrong + 1;
    if (valid_out && {%(piped_words)s} !== past[latency - 1][%(top)d - 2:0]) wrong = wrong + 1;
    samples = samples + valid_out; spikes = spikes + spike; paused = paused + (spike && !en);
  end
end
initial begin
  for (i = 0; i < 16; i = i + 1) past[i] = 0;
  #2 rst = 1; #20 rst = 0;
  for (clocks = 0; clocks < 3000; clocks = clocks + 1) begin
    @(posedge clk);
    if (clocks == 1500) begin
      #1 while (!dut.spike_core) @(posedge clk) #1;
      #1 rst = 1; repeat (2) @(posedge clk); #2 rst = 0; end
  end
  $display("%%0d %%0d %%0d %%0d %%0d", wrong, samples, spikes, paused, latency);
  $finish(0);
end
endmodule
"""


def _connections(neuron: CompiledNeuron, suffix: str) -> str:
    """Connect the output of every state."""
    return ", ".join(f".{state}_out({state}{suffix})" for state in neuron.ports.states)


@needs_icarus
@pytest.mark.parametrize("stages", [1, 2, 3, 7])
@pytest.mark.parametrize("compiled", [leaky, adapting, lambda: leaky("E_L")])
def test_every_sample_comes_out_after_the_stated_latency(
    tmp_path: Path, compiled: Callable[[], CompiledNeuron], stages: int
) -> None:
    """Pauses and clocks without a sample neither step the neuron nor lose a spike."""
    neuron = compiled()
    states = neuron.ports.states
    widths = neuron.ports.parameter_widths
    bench = _BENCH % {
        "name": neuron.name,
        "wires": "\n".join(f"wire signed [15:0] {state}, {state}_direct;" for state in states),
        "extra": "".join(f".{name}(extra), " for name in widths),
        "piped": _connections(neuron, ""),
        "direct": _connections(neuron, "_direct"),
        "piped_words": ", ".join(states),
        "direct_words": ", ".join(f"{state}_direct" for state in states),
        "top": 16 * len(states) + 1,
        "bits": (stages + 2).bit_length() - 1,
    }
    wrapper = generate_pipeline_wrapper(
        neuron.name, dict.fromkeys(states, "a"), stages=stages, params=widths
    )
    (report,) = simulate(tmp_path, bench, wrapper, neuron.verilog)
    wrong, samples, spikes, paused, latency = map(int, report.split())
    assert (wrong, latency) == (0, stages + 2)
    assert samples > 1000 and spikes > 30 and paused > 5


@pytest.mark.parametrize("target", ["artix7", "ice40", "loihi2"])
def test_the_target_chooses_the_stages(target: str) -> None:
    """Four multiplies in a row take the stages of the analysis at the target's clock."""
    chosen = generate_pipeline_wrapper(
        "leaky", {"v": "a * b * c * d * e", "w": "a * b"}, target=target
    )
    needed = pipeline_stages_needed(4, get_profile(target).max_freq_mhz or 100)
    assert chosen == generate_pipeline_wrapper(
        "leaky", {"v": "a * b * c * d * e", "w": "a"}, stages=needed
    )
    assert "in a row on it: 4. No stage shortens it." in chosen


def test_there_is_at_least_one_stage() -> None:
    """A sum needs no register, and zero stages are written as one."""
    one = generate_pipeline_wrapper("leaky", {"v": "a + b"}, stages=1)
    assert generate_pipeline_wrapper("leaky", {"v": "a + b"}) == one
    assert generate_pipeline_wrapper("leaky", {"v": "a + b"}, stages=0) == one


@pytest.mark.parametrize("stages", [-1, 1.0, True])
def test_a_number_of_stages_is_not_negative(stages: int) -> None:
    """Such a value used to give text that is no circuit."""
    with pytest.raises(ValueError, match="stages must be an integer of at least 0"):
        generate_pipeline_wrapper("leaky", {"v": "a"}, stages=stages)


def test_a_neuron_without_equations_is_refused() -> None:
    """The states are the names of the equations."""
    with pytest.raises(ValueError, match="at least one state"):
        generate_pipeline_wrapper("leaky", {})


@pytest.mark.parametrize("name", ["I", "valid_in", "latency", "I_pipe_1", "P_A_pipe_0", "v_reg"])
def test_a_parameter_does_not_take_a_name_of_the_wrapper(name: str) -> None:
    """The text would declare the name twice."""
    with pytest.raises(ValueError, match=f"declare a name twice: .*'{name}'"):
        generate_pipeline_wrapper("leaky", {"v": "a"}, stages=2, params={"P_A": 16, name: 16})
