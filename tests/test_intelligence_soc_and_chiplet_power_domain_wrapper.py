# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the clock-gating wrapper

"""Stop and wake a neuron in simulation and compare it with one that is never gated."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from sc_neurocore.compiler.intelligence import generate_power_domain_wrapper
from tests.neuron_rtl_support import needs_icarus, simulate
from tests.wrapped_neuron_support import CompiledNeuron, adapting, leaky

# The inputs change after the rising edge, as registers change them. ``quiet`` counts the
# edges without a sleep request; the free neuron steps on every clock that is enabled then.
_BENCH = """
module bench;
reg clk = 0, rst = 0, en = 0, power_down = 0; reg signed [15:0] I_t = 0;
always #5 clk = !clk;
%(wires)s
wire spike, free_spike, power_state;
%(name)s_pg dut(.clk(clk), .rst(rst), .en(en), .power_down(power_down), .I_t(I_t), %(gated)s,
  .spike_out(spike), .power_state(power_state));
integer quiet = 0, seed = %(seed)d, wrong = 0, steps = 0, pulses = 0, spikes = 0, asleep = 0, clocks;
wire step = en && !power_down && quiet == %(wakeup)d;
%(name)s free(.clk(clk), .rst(rst), .en(step), .I_t(I_t), %(free)s, .spike_out(free_spike));
always @(posedge clk or posedge rst)
  if (rst) quiet <= 0; else if (power_down) quiet <= 0; else if (quiet < %(wakeup)d) quiet <= quiet + 1;
always @(posedge dut.core.clk) begin
  pulses = pulses + 1;
  #5 if (clk) $fatal(1, "the clock of the neuron is shorter than half a period");
end
always @(posedge clk) begin
  steps = steps + step; asleep = asleep + (quiet < %(wakeup)d);
  #1 en = $random(seed) %% 4 != 0;
  power_down = power_down ? $random(seed) %% 8 != 0 : $random(seed) %% 32 == 0;
  I_t = ($random(seed) & 4095) + 256;
end
always @(negedge clk) if (!rst) begin
  if ({%(gated_words)s, spike, power_state} !== {%(free_words)s, free_spike, quiet < %(wakeup)d}) wrong = wrong + 1;
  spikes = spikes + spike;
end
initial begin
  #2 rst = 1; #10 rst = 0;
  for (clocks = 0; clocks < 4000; clocks = clocks + 1) begin
    @(negedge clk);
    if (clocks == 2000) begin #2 rst = 1; #1 rst = 0; end
  end
  $display("%%0d %%0d %%0d %%0d %%0d", wrong, steps, pulses, spikes, asleep);
  $finish(0);
end
endmodule
"""


def _connections(neuron: CompiledNeuron, suffix: str) -> str:
    """Connect the output of every state."""
    return ", ".join(f".{state}_out({state}{suffix})" for state in neuron.ports.states)


@needs_icarus
@pytest.mark.parametrize("wakeup", [1, 2, 4, 5])
@pytest.mark.parametrize("compiled", [leaky, adapting])
def test_a_gated_neuron_steps_like_a_free_one(
    tmp_path: Path, compiled: Callable[[], CompiledNeuron], wakeup: int
) -> None:
    """Under random pauses and sleep requests the outputs agree in every clock."""
    neuron = compiled()
    states = neuron.ports.states
    bench = _BENCH % {
        "name": neuron.name,
        "wires": "\n".join(f"wire signed [15:0] {state}, {state}_free;" for state in states),
        "gated": _connections(neuron, ""),
        "free": _connections(neuron, "_free"),
        "gated_words": ", ".join(states),
        "free_words": ", ".join(f"{state}_free" for state in states),
        "wakeup": wakeup,
        "seed": 7 + wakeup,
    }
    wrapper = generate_power_domain_wrapper(
        neuron.name, state_vars=list(states), wakeup_cycles=wakeup
    )
    (report,) = simulate(tmp_path, bench, wrapper, neuron.verilog)
    wrong, steps, pulses, spikes, asleep = map(int, report.split())
    assert wrong == 0
    assert pulses == steps
    assert steps > 1000 and spikes > 30 and asleep > 500


@needs_icarus
def test_parameter_inputs_reach_the_neuron(tmp_path: Path) -> None:
    """The neuron behind the gate settles at the voltage on the input of the wrapper."""
    neuron = leaky("E_L")
    bench = """
module bench;
reg clk = 0, rst = 0; wire signed [15:0] voltage; wire spike, power_state;
always #5 clk = !clk;
leaky_pg dut(.clk(clk), .rst(rst), .en(1'b1), .power_down(1'b0), .I_t(16'sd0), .P_E_L(-16'sd15360),
  .v_out(voltage), .spike_out(spike), .power_state(power_state));
initial begin
  @(negedge clk) rst = 1; @(negedge clk) rst = 0;
  repeat (200) @(negedge clk); $display("%0d", voltage);
  $finish(0);
end
endmodule
"""
    wrapper = generate_power_domain_wrapper(neuron.name, params=neuron.ports.parameter_widths)
    (settled,) = simulate(tmp_path, bench, wrapper, neuron.verilog)
    assert round(int(settled) / 256) == -60


@pytest.mark.parametrize("cycles", [0, -1, 2.0, True])
def test_the_wake_up_takes_at_least_one_clock(cycles: int) -> None:
    """No clocks at all gave a counter that never reached its end."""
    with pytest.raises(ValueError, match="wakeup_cycles must be a positive integer"):
        generate_power_domain_wrapper("leaky", wakeup_cycles=cycles)


@pytest.mark.parametrize("signals", [[], ["v_out"], ["spike_out", "alarm"]])
def test_an_output_without_a_driver_is_refused(signals: list[str]) -> None:
    """Any other name used to become an output that nothing drives."""
    with pytest.raises(ValueError, match=r"always_on_signals can only be \['spike_out'\]"):
        generate_power_domain_wrapper("leaky", always_on_signals=signals)


def test_the_default_output_can_be_named() -> None:
    """The one possible choice gives the same text as leaving it out."""
    named = generate_power_domain_wrapper("leaky", always_on_signals=["spike_out"])
    assert named == generate_power_domain_wrapper("leaky")


@pytest.mark.parametrize("name", ["power_down", "active", "gated_clk", "stepped", "v_core"])
def test_a_parameter_does_not_take_a_name_of_the_wrapper(name: str) -> None:
    """The text would declare the name twice."""
    with pytest.raises(ValueError, match=f"declare a name twice: \\['{name}'\\]"):
        generate_power_domain_wrapper("leaky", params={name: 1})
