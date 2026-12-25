# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the reward-modulated STDP synapse in Verilog

"""Simulate the reward-modulated synapse and compare every register with its equations."""

from __future__ import annotations

import math
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tests.neuron_rtl_support import needs_icarus, simulate

_HDL = Path(__file__).resolve().parents[1] / "hdl"
_RTL = (_HDL / "sc_rstdp_synapse.v").read_text(encoding="utf-8")

Event = tuple[int, int, int]
"""Pre spike, post spike and reward of one clock."""

pytestmark = needs_icarus


@dataclass(frozen=True)
class Synapse:
    """Parameters of the module, all as integers of its fixed-point format."""

    bits: int = 16
    fraction: int = 8
    w_max: int = 0x7F00
    w_init: int = 0x0100
    trace_decay: int = 0xF0
    elig_decay: int = 0xF8
    a_plus: int = 3
    a_minus: int = 4

    def expected(self, events: Sequence[Event]) -> list[tuple[int, ...]]:
        """Return what the module shows after each clock, computed with unbounded integers."""
        one, top = 1 << self.fraction, (1 << self.bits - 1) - 1
        largest = (1 << self.bits + self.fraction - 1) - 1
        weight, pre, post, elig, current = min(self.w_init, self.w_max), 0, 0, 0, 0
        shown: list[tuple[int, ...]] = []
        for pre_spike, post_spike, reward in events:
            if pre_spike:
                current = weight
            learned = pre * self.a_plus * post_spike - post * self.a_minus * pre_spike
            weight = min(max(weight + _towards_zero(reward * elig, one * one), 0), self.w_max)
            elig = _towards_zero(elig * self.elig_decay, one) + learned
            elig = min(max(elig, -largest), largest)
            pre = min(pre * self.trace_decay // one + pre_spike * one, top)
            post = min(post * self.trace_decay // one + post_spike * one, top)
            shown.append((weight, pre, post, _towards_zero(elig, one), current, pre_spike))
        return shown

    def simulated(self, directory: Path, events: Sequence[Event]) -> list[tuple[int, ...]]:
        """Return the same values from Icarus, and check the reset at both ends."""
        width = self.bits
        values = {
            "DATA_WIDTH": f"{width}",
            "FRACTION": f"{self.fraction}",
            "W_MAX": f"{width}'d{self.w_max}",
            "W_INIT": f"{width}'d{self.w_init}",
            "TRACE_DECAY": f"{width}'d{self.trace_decay}",
            "ELIG_DECAY": f"{width}'d{self.elig_decay}",
            "A_PLUS": f"{width}'d{self.a_plus}",
            "A_MINUS": f"{width}'d{self.a_minus}",
        }
        parameters = ", ".join(f".{name}({value})" for name, value in values.items())
        (directory / "events.txt").write_text(
            "".join(f"{a} {b} {reward}\n" for a, b, reward in events), encoding="utf-8"
        )
        bench = f"""module bench;
  reg clk = 0, rst_n = 1, pre = 0, post = 0;
  reg signed [{width - 1}:0] reward = 0;
  wire signed [{width - 1}:0] weight, current, eligibility;
  wire valid;
  integer file, a, b, r;
  sc_rstdp_synapse #({parameters}) dut(.clk(clk), .rst_n(rst_n), .pre_spike(pre),
    .post_spike(post), .reward(reward), .weight(weight), .current_out(current),
    .current_valid(valid), .eligibility(eligibility));
  always #5 clk = ~clk;
  task show;
    $display("%0d %0d %0d %0d %0d %0d", weight, $signed(dut.pre_trace), $signed(dut.post_trace),
             eligibility, current, valid);
  endtask
  initial begin
    @(negedge clk) rst_n = 0;
    #1 show;
    @(negedge clk) rst_n = 1;
    file = $fopen("events.txt", "r");
    while ($fscanf(file, "%d %d %d", a, b, r) == 3) begin
      pre = a; post = b; reward = r;
      @(negedge clk) show;
    end
    pre = 1; post = 1;
    #1 rst_n = 0;
    #1 show;
    @(negedge clk) show;
    $finish(0);
  end
endmodule
"""
        lines = simulate(directory, bench, _RTL)
        first, *shown, reset, held = [tuple(map(int, line.split())) for line in lines]
        start = (min(self.w_init, self.w_max), 0, 0, 0, 0, 0)
        assert (first, reset, held) == (start, start, start)
        return shown


def _towards_zero(value: int, divisor: int) -> int:
    """Divide and drop the remainder."""
    return abs(value) // divisor * (1 if value >= 0 else -1)


@st.composite
def _synapses(draw: st.DrawFn) -> Synapse:
    """Draw a format and parameters that the module admits."""
    bits = draw(st.integers(2, 24))
    word = st.integers(0, (1 << bits) - 1)
    return Synapse(
        bits=bits,
        fraction=draw(st.integers(0, bits - 1)),
        w_max=draw(st.integers(0, (1 << bits - 1) - 1)),
        w_init=draw(word),
        trace_decay=draw(word),
        elig_decay=draw(word),
        a_plus=draw(word),
        a_minus=draw(word),
    )


@settings(max_examples=40, deadline=None)
@given(synapse=_synapses(), data=st.data())
def test_every_format_follows_the_equations(synapse: Synapse, data: st.DataObject) -> None:
    """No width, fraction or parameter makes a register differ from the exact integers."""
    limit = 1 << synapse.bits - 1
    event = st.tuples(st.integers(0, 1), st.integers(0, 1), st.integers(-limit, limit - 1))
    events = data.draw(st.lists(event, min_size=1, max_size=60))
    with tempfile.TemporaryDirectory() as directory:
        assert synapse.simulated(Path(directory), events) == synapse.expected(events)


def test_a_burst_keeps_a_trace_that_can_learn(tmp_path: Path) -> None:
    """A trace decays during a burst too, and at decay 1.0 it stops at the largest value."""
    burst: list[Event] = [(1, 0, 0)] * 200 + [(0, 1, 0)]
    decaying = Synapse().simulated(tmp_path, burst)
    assert decaying == Synapse().expected(burst)
    assert decaying[199][1] == 4081
    assert decaying[200][3] == 47
    held = Synapse(trace_decay=256).simulated(tmp_path, burst)
    assert held[199][1] == 0x7FFF
    assert held[200][3] == 3 * 0x7FFF // 256


def test_simultaneous_spikes_count_for_both_sides(tmp_path: Path) -> None:
    """Potentiation does not replace the depression of the same clock."""
    both: list[Event] = [(1, 1, 0), (1, 1, 0)]
    assert Synapse().simulated(tmp_path, both)[1][3] == -1
    assert Synapse(a_plus=4, a_minus=3).simulated(tmp_path, both)[1][3] == 1
    assert Synapse(a_plus=4, a_minus=4).simulated(tmp_path, both)[1][3] == 0


def test_both_signs_of_the_eligibility_mirror_each_other(tmp_path: Path) -> None:
    """Exchanged spikes with equal amplitudes give the opposite weight change at every reward."""
    middle = Synapse(w_init=0x4000, a_plus=0x40, a_minus=0x40)
    pair: list[Event] = [(1, 0, 0), (0, 1, 0), (0, 0, 700), (0, 0, -90), (0, 0, 1), (0, 0, 32767)]
    swapped: list[Event] = [(b, a, reward) for a, b, reward in pair]
    for up, down in zip(
        middle.simulated(tmp_path, pair), middle.simulated(tmp_path, swapped), strict=True
    ):
        assert up[0] - 0x4000 == 0x4000 - down[0]
        assert up[3] == -down[3]


@pytest.mark.parametrize("order", ["pre before post", "post before pre"])
def test_a_forgotten_pair_does_not_move_the_weight(tmp_path: Path, order: str) -> None:
    """An eligibility of either sign ends at zero, so a late reward changes nothing."""
    first: list[Event] = [(1, 0, 0), (0, 1, 0)]
    if order == "post before pre":
        first.reverse()
    silence: list[Event] = [(0, 0, 0)] * 400
    reward: list[Event] = [(0, 0, 0x7FFF)] * 50
    shown = Synapse().simulated(tmp_path, first + silence + reward)
    assert shown[1][3] == (3 if order == "pre before post" else -4)
    assert {(row[0], row[3]) for row in shown[-51:]} == {(0x0100, 0)}


def test_a_reward_beyond_the_word_stops_at_the_bounds(tmp_path: Path) -> None:
    """A large product goes to the nearer bound and never comes back from the other side."""
    strong = Synapse(a_plus=0x200, a_minus=0x200)
    up: list[Event] = [(1, 0, 0), (0, 1, 0), (0, 0, 0x4000)]
    down: list[Event] = [(0, 1, 0), (1, 0, 0), (0, 0, 0x4000)]
    assert strong.simulated(tmp_path, up)[-1][0] == 0x7F00
    assert strong.simulated(tmp_path, down)[-1][0] == 0


@pytest.mark.parametrize("lag", [1, 5, 12])
@pytest.mark.parametrize("delay", [0, 10, 40])
def test_the_weight_change_has_both_time_constants(tmp_path: Path, lag: int, delay: int) -> None:
    """Spike pairs, eligibility and reward combine as in the publication.

    Izhikevich, Cerebral Cortex 17(10), 2443-2452, 2007: the spike pair adds the STDP value
    A * exp(-lag / tau) to the eligibility c, c decays with its own time constant, and the
    weight changes by c times the reward. A pair of neighbouring clocks counts as lag 0.
    """
    synapse = Synapse(
        bits=24,
        fraction=16,
        w_max=0x7F0000,
        w_init=0x400000,
        trace_decay=round(math.exp(-1 / 20) * 65536),
        elig_decay=round(math.exp(-1 / 50) * 65536),
        a_plus=0x8000,
        a_minus=0x8000,
    )
    events: list[Event] = [(1, 0, 0)] + [(0, 0, 0)] * (lag - 1) + [(0, 1, 0)]
    events += [(0, 0, 0)] * delay + [(0, 0, 2 * 65536)]
    change = (synapse.simulated(tmp_path, events)[-1][0] - 0x400000) / 65536
    exact = 0.5 * math.exp(-(lag - 1) / 20) * math.exp(-delay / 50) * 2.0
    assert change == pytest.approx(exact, rel=1e-3)


def test_the_bench_of_the_module_passes(tmp_path: Path) -> None:
    """The hand-written bench of the folder ends without a failure."""
    bench = (_HDL / "tb_sc_rstdp_synapse.v").read_text(encoding="utf-8")
    renamed = bench.replace("module tb_sc_rstdp_synapse;", "module bench;")
    assert simulate(tmp_path, renamed, _RTL)[-1] == "PASS: 5 checks"
