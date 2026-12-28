# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Simultaneous circular pipeline tests

"""Exercise the generated ready/valid interface against the scalar oracle."""

import subprocess
from pathlib import Path
from typing import Any

import pytest

from sc_neurocore.compiler import evaluate_cordic
from sc_neurocore.compiler.cordic_pair import (
    PairRoute,
    Profile,
    emit_cordic_pair_verilog,
    pair_transfer_cycles,
    select_pair_route,
)
from tools.host_limits import time_limit


def test_invalid_pair_profile() -> None:
    """Reject unsupported profile names before generating HDL."""
    invalid: Any = "auto"
    with pytest.raises(ValueError, match="compact, throughput or deep"):
        emit_cordic_pair_verilog(invalid)


@pytest.mark.parametrize(
    ("profile", "cycles", "exhaustive"),
    [
        ("compact", 24, False),
        ("compact", 24, True),
        ("throughput", 45, False),
        ("throughput", 45, True),
        ("deep", 60, False),
        ("deep", 60, True),
    ],
)
def test_pair_pipeline(tmp_path: Path, profile: Profile, cycles: int, exhaustive: bool) -> None:
    """Check first transfer, ordering, stalls, reset flushing and signed outputs."""
    route = select_pair_route(
        [
            PairRoute("compact", 50_000_000, 2200),
            PairRoute("throughput", 75_000_000, 3200),
            PairRoute("deep", 80_000_000, 3700),
        ],
        pairs={"compact": 1, "throughput": 100, "deep": 1024}[profile],
        max_burst_ns={"compact": 480, "throughput": 1920, "deep": 13538}[profile],
    )
    assert route.profile == profile
    assert pair_transfer_cycles(route.profile) == cycles
    codes = [-32768, 32767, -1, 0, 1, -402, 402, -804, 804]
    codes.extend(range(-32768, 32768, 251))
    if exhaustive:
        # Range reduction in all pipelines relies on the complete
        # signed Q8.8 domain. An odd stride visits every code exactly once.
        codes = [((i * 40503) & 65535) - 32768 for i in range(65536)]
    words = []
    for angle in codes:
        sine = evaluate_cordic("sin", angle, data_width=16, fraction=8)
        cosine = evaluate_cordic("cos", angle, data_width=16, fraction=8)
        words.append(f"{angle & 65535:04x}{sine & 65535:04x}{cosine & 65535:04x}")
    (tmp_path / "vectors.hex").write_text("\n".join(words) + "\n", encoding="ascii")
    (tmp_path / "pair.v").write_text(emit_cordic_pair_verilog(route.profile), encoding="ascii")
    (tmp_path / "bench.v").write_text(_BENCH, encoding="ascii")
    subprocess.run(
        [
            "iverilog",
            "-g2012",
            "-s",
            "tb",
            f"-DTOP=cordic_pair_{profile}",
            f"-DN={len(codes)}",
            f"-DCYCLES={cycles}",
            "-o",
            "sim",
            "pair.v",
            "bench.v",
        ],
        cwd=tmp_path,
        check=True,
        timeout=time_limit(30),
    )
    subprocess.run(
        ["vvp", "sim"], cwd=tmp_path, check=True, timeout=time_limit(180 if exhaustive else 30)
    )


_BENCH = """
module tb;
  reg clk=0, rst=1, valid=0, ready=0;
  reg signed [15:0] angle=0;
  wire accept, present;
  wire signed [15:0] sine, cosine;
  reg [47:0] vectors[0:`N-1];
  integer sent=0, received=0, cycle=0;
  reg stalled=0, blocked=0;
  always #1 clk=~clk;
  `TOP dut(clk,rst,valid,accept,angle,present,ready,sine,cosine);
  initial begin
    $readmemh("vectors.hex",vectors);
    @(negedge clk);
    rst=0; valid=1;
    repeat(`CYCLES+5) @(negedge clk);
    if(accept!==0 || present!==1) $fatal(1,"fill");
    rst=1;
    @(negedge clk);
    if(accept!==0 || present!==0 || {sine,cosine}!==0) $fatal(1,"reset");
    rst=0;
    while(received<`N) begin
      valid=sent<`N;
      if(valid) angle=vectors[sent][47:32];
      ready=cycle<`CYCLES+2 || cycle%31>=11;
      @(posedge clk);
      if(cycle==0 && accept!==1) $fatal(1,"initial acceptance");
      if(cycle<=`CYCLES && present!==(cycle==`CYCLES)) $fatal(1,"latency");
      if(stalled && present!==1) $fatal(1,"valid dropped");
      if(present && {sine,cosine}!==vectors[received][31:0]) $fatal(1,"pair");
      stalled=present && !ready;
      if(!accept && valid) blocked=1;
      if(valid && accept) sent=sent+1;
      if(present && ready) received=received+1;
      cycle=cycle+1;
      if(cycle>4*`N) $fatal(1,"timeout");
      @(negedge clk);
    end
    if(!blocked || sent!=`N || present!==0) $fatal(1,"drain");
    $finish;
  end
endmodule
"""


def test_burst_crossover() -> None:
    """Select the fastest complete burst and prefer fewer cells on exact ties."""
    small = PairRoute("compact", 50_000_000, 2200)
    fast = PairRoute("throughput", 75_000_000, 3200)
    routes = [fast, small]
    # At 19 pairs, 42 slower clocks and 63 faster clocks take equal time.
    assert select_pair_route(routes, pairs=19) == small
    assert select_pair_route(reversed(routes), pairs=20) == fast
    assert select_pair_route(routes, pairs=19, downstream_cycles=1) == fast
    assert select_pair_route(routes, pairs=100, max_logic_cells=2200) == small
    assert select_pair_route(routes, pairs=1, min_pairs_per_second=75_000_000) == fast
    assert select_pair_route(routes, pairs=200, max_first_ns=480) == small
    assert select_pair_route(routes, pairs=200, max_first_ns=600) == fast
    assert select_pair_route([small, fast], pairs=10**20) == fast


def test_unsatisfied_pair_budget() -> None:
    """Fail when no single implementation satisfies every constraint."""
    routes = [PairRoute("compact", 50_000_000, 2200), PairRoute("throughput", 75_000_000, 3200)]
    with pytest.raises(ValueError, match="No feasible"):
        select_pair_route([], pairs=1)
    with pytest.raises(ValueError, match="No feasible"):
        select_pair_route(routes, pairs=1, max_first_ns=599, min_pairs_per_second=50_000_001)
    with pytest.raises(ValueError, match="No feasible"):
        select_pair_route(routes, pairs=1, max_first_ns=480, downstream_cycles=1)
    with pytest.raises(ValueError, match="No feasible"):
        select_pair_route(routes, pairs=1, max_logic_cells=2199)


@pytest.mark.parametrize("invalid", [True, -1, 1.5, "1"])
def test_bad_pair_measurements(invalid: Any) -> None:
    """Disallow implicit coercion, negative budgets and malformed route measurements."""
    route = PairRoute("compact", 1, 1)
    with pytest.raises(ValueError, match="clock_hz"):
        PairRoute("compact", invalid, 1)
    with pytest.raises(ValueError, match="logic_cells"):
        PairRoute("compact", 1, invalid)
    for key in (
        "pairs",
        "max_first_ns",
        "max_burst_ns",
        "min_pairs_per_second",
        "max_logic_cells",
        "downstream_cycles",
    ):
        options: dict[str, Any] = {"pairs": 1, key: invalid}
        with pytest.raises(ValueError, match=key):
            select_pair_route([route], **options)


def test_pair_selection_boundaries() -> None:
    """Retain deterministic ordering at equal costs and validate profile names."""
    invalid: Any = "other"
    with pytest.raises(ValueError, match="compact, throughput or deep"):
        PairRoute(invalid, 1, 1)
    with pytest.raises(ValueError, match="clock_hz"):
        PairRoute("compact", 0, 1)
    slow = PairRoute("compact", 50_000_000, 1)
    fast = PairRoute("throughput", 75_000_000, 1)
    with pytest.raises(ValueError, match="pairs"):
        select_pair_route([slow], pairs=0)
    assert select_pair_route([fast, slow], pairs=19) == slow
    assert select_pair_route([slow, fast], pairs=19) == slow


def test_deep_route_constraints() -> None:
    """Select by full burst time and include downstream cycles in the latency limit."""
    fast = PairRoute("throughput", 75_000_000, 3200)
    deep = PairRoute("deep", 80_000_000, 3700)
    routes = [deep, fast]
    assert select_pair_route(routes, pairs=181) == fast
    assert select_pair_route(routes, pairs=182) == deep
    assert select_pair_route(routes, pairs=181, downstream_cycles=1) == deep
    assert select_pair_route(routes, pairs=1024, max_logic_cells=3699) == fast
    assert select_pair_route(routes, pairs=1024, downstream_cycles=1, max_first_ns=762) == fast
    assert select_pair_route(routes, pairs=1024, downstream_cycles=1, max_first_ns=763) == deep
    assert select_pair_route(routes, pairs=1, min_pairs_per_second=80_000_000) == deep
    tied = PairRoute("deep", 80_000_000, 3200)
    assert select_pair_route([tied, fast], pairs=181) == fast
    assert select_pair_route([fast, tied], pairs=181) == fast


def test_pair_burst_deadline() -> None:
    """Count the final transfer, including pipeline fill and downstream delay."""
    route = PairRoute("deep", 80_000_000, 3700)
    # At 12.5 ns per cycle, 60 + 2 + 3 - 1 intervals take exactly 800 ns.
    assert select_pair_route([route], pairs=3, downstream_cycles=2, max_burst_ns=800) == route
    with pytest.raises(ValueError, match="No feasible"):
        select_pair_route([route], pairs=3, downstream_cycles=2, max_first_ns=775, max_burst_ns=799)
    with pytest.raises(ValueError, match="max_burst_ns"):
        select_pair_route([route], pairs=1, max_burst_ns=0)


def test_pair_burst_fractional_deadline() -> None:
    """Reject half a nanosecond over budget even beyond floating-point precision."""
    route = PairRoute("deep", 80_000_000, 3700)
    count = 2**54
    floor_ns = (count + 59) * 25 // 2
    with pytest.raises(ValueError, match="No feasible"):
        select_pair_route([route], pairs=count, max_burst_ns=floor_ns)
    assert select_pair_route([route], pairs=count, max_burst_ns=floor_ns + 1) == route
