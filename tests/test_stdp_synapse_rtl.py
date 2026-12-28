# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# © Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Real Verilog arithmetic and fixed-point parity

"""Verify clocked STDP RTL against an unbounded integer fixed-point recurrence."""

from __future__ import annotations

from pathlib import Path
import random
import subprocess

import pytest

from tools.host_limits import time_limit


def _reference(
    events: list[tuple[int, int]],
    bits: int,
    fraction: int,
    maximum: int,
    decay: int,
    plus: int,
    minus: int,
) -> list[tuple[int, int, int, int, int]]:
    """Calculate the weight, trace and current sequence using unbounded integers."""
    weight = min(1 << fraction, maximum)
    pre_trace = post_trace = current = 0
    limit = (1 << (bits - 1)) - 1
    result = []
    for pre, post in events:
        previous_weight = weight
        # Learning observes entry traces, excluding this clock's spike bumps.
        delta = (plus * pre_trace >> fraction) * post - (minus * post_trace >> fraction) * pre
        weight = min(maximum, max(0, weight + delta))
        pre_trace = min(limit, (pre_trace * decay >> fraction) + (pre << fraction))
        post_trace = min(limit, (post_trace * decay >> fraction) + (post << fraction))
        if pre:
            current = previous_weight
        result.append((weight, pre_trace, post_trace, current, pre))
    return result


def _simulate(
    tmp_path: Path,
    events: list[tuple[int, int]],
    *,
    bits: int = 16,
    fraction: int = 8,
    maximum: int = 0x7F00,
    decay: int = 240,
    plus: int = 3,
    minus: int = 4,
    standard: str = "2001",
) -> list[tuple[int, ...]]:
    """Run the clocked plasticity RTL and read one state per stimulus pair."""
    lines = ["#1 clk=1; #1 clk=0; rst_n=1;"]
    for pre, post in events:
        lines.append(
            f"pre_spike={pre}; post_spike={post}; #1 clk=1; "
            '#1 $display("S %0d %0d %0d %0d %0d", $signed(weight), '
            "$signed(dut.pre_trace),$signed(dut.post_trace),$signed(current_out),"
            "current_valid); #1 clk=0;"
        )
    # Asynchronous reset must restore a bounded initial weight and clear output state.
    lines.append(
        'rst_n=0; #1 $display("R %0d %0d %0d %0d %0d", $signed(weight), '
        "$signed(dut.pre_trace),$signed(dut.post_trace),$signed(current_out),"
        "current_valid); $finish;"
    )
    (tmp_path / "tb.v").write_text(
        f"module tb; reg clk=0,rst_n=0,pre_spike=0,post_spike=0; wire signed [{bits - 1}:0] "
        "weight,current_out; wire current_valid; "
        f"sc_stdp_synapse #(.DATA_WIDTH({bits}),.FRACTION({fraction}),.W_MAX({bits}'d{maximum}),"
        f".TRACE_DECAY({bits}'d{decay}),.A_PLUS({bits}'d{plus}),.A_MINUS({bits}'d{minus})) "
        "dut(clk,rst_n,pre_spike,post_spike,weight,current_out,current_valid); "
        "initial begin " + " ".join(lines) + " end endmodule"
    )
    rtl = Path(__file__).resolve().parents[1] / "hdl/sc_stdp_synapse.v"
    compiled = subprocess.run(
        [
            "iverilog",
            "-g" + standard,
            "-Wall",
            "-s",
            "tb",
            "-o",
            str(tmp_path / "sim"),
            str(rtl),
            str(tmp_path / "tb.v"),
        ],
        capture_output=True,
        text=True,
        timeout=time_limit(20),
        check=False,
    )
    (tmp_path / "compile.log").write_text(compiled.stdout + compiled.stderr)
    assert compiled.returncode == 0, compiled.stderr
    result = subprocess.run(
        ["vvp", str(tmp_path / "sim")],
        capture_output=True,
        text=True,
        timeout=time_limit(20),
        check=True,
    )
    (tmp_path / "simulation.log").write_text(result.stdout + result.stderr)
    rows = [
        tuple(map(int, line.split()[1:]))
        for line in result.stdout.splitlines()
        if line.startswith("S ")
    ]
    reset = [
        tuple(map(int, line.split()[1:]))
        for line in result.stdout.splitlines()
        if line.startswith("R ")
    ]
    assert reset == [(min(1 << fraction, maximum), 0, 0, 0, 0)]
    return rows


@pytest.mark.parametrize("standard", ["2001", "2005", "2012"])
def test_stdp_burst_and_simultaneous_updates_follow_integer_reference(
    tmp_path: Path, standard: str
) -> None:
    """Decay persists in bursts and simultaneous spikes apply the trace-scaled net delta."""
    rng = random.Random(211)
    events = [(1, 0)] * 140 + [(0, 1)] * 30 + [(1, 1)] * 30 + [(0, 0)] * 20
    events += [(rng.randrange(2), rng.randrange(2)) for _ in range(300)]
    assert _simulate(tmp_path, events, standard=standard) == _reference(
        events, 16, 8, 0x7F00, 240, 3, 4
    )


@pytest.mark.parametrize(
    "events",
    [[(1, 0), (0, 1)], [(0, 1), (1, 0)], [(1, 0), (1, 1), (1, 1)], [(0, 1), (1, 1), (1, 1)]],
)
def test_stdp_large_updates_clamp_without_signed_overflow(
    tmp_path: Path, events: list[tuple[int, int]]
) -> None:
    """Large positive, negative and simultaneous deltas saturate in widened arithmetic."""
    assert _simulate(tmp_path, events, plus=32767, minus=65535) == _reference(
        events, 16, 8, 0x7F00, 240, 32767, 65535
    )


def test_stdp_trace_bumps_saturate_at_signed_maximum(tmp_path: Path) -> None:
    """Unity decay and repeated spikes cannot wrap the eligibility traces negative."""
    events = [(1, 1)] * 200
    observed = _simulate(tmp_path, events, decay=256)
    assert observed == _reference(events, 16, 8, 0x7F00, 256, 3, 4)
    assert observed[-1][1:3] == (32767, 32767)


@pytest.mark.parametrize(
    "bits,fraction,maximum,decay",
    [
        (8, 0, 100, 1),
        (8, 4, 100, 15),
        (16, 8, 128, 240),
        (16, 8, 32512, 65535),
        (16, 15, 32512, 32768),
        (24, 8, 0x7FFFFF, 240),
    ],
)
def test_stdp_parameterized_formats_and_bounded_reset(
    tmp_path: Path, bits: int, fraction: int, maximum: int, decay: int
) -> None:
    """Width and fractional-bit changes preserve the same documented integer recurrence."""
    events = [(1, 0), (0, 0), (0, 1), (1, 1)] * 20
    assert _simulate(
        tmp_path, events, bits=bits, fraction=fraction, maximum=maximum, decay=decay
    ) == _reference(events, bits, fraction, maximum, decay, 3, 4)
