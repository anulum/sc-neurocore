# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — the monitors of network contracts against their replay

"""A monitor in hardware and the replay in Python find the same violation of a contract."""

from __future__ import annotations

import random
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

import pytest

from sc_neurocore.formal import (
    DenseLIFNetworkSpec,
    NetworkAntagonisticOutputExclusion,
    NetworkOutputTemporalSeparation,
    NetworkPopulationCoactivationCap,
    NetworkPopulationInactivityBound,
    NetworkPopulationSilenceAfterCoactivation,
    NetworkRateBound,
    NetworkRefractoryInvariant,
    compile_network_antagonistic_exclusion_sva,
    compile_network_population_coactivation_sva,
    compile_network_population_inactivity_sva,
    compile_network_population_silence_sva,
    compile_network_rate_bound_sva,
    compile_network_refractory_sva,
    compile_network_temporal_separation_sva,
    replay_antagonistic_counterexample,
    replay_population_coactivation_counterexample,
    replay_population_inactivity_counterexample,
    replay_population_silence_counterexample,
    replay_rate_bound_counterexample,
    replay_refractory_counterexample,
    replay_temporal_separation_counterexample,
)
from tools.host_limits import time_limit

_NETWORK = DenseLIFNetworkSpec("net", input_width=2, output_width=3, state_width=8)

_RATE = [NetworkRateBound("c", 0, 4, 2), NetworkRateBound("c", 2, 3, 1)]
_REST = [NetworkRefractoryInvariant("c", 1, 1), NetworkRefractoryInvariant("c", 0, 3)]
_EXCLUSION = NetworkAntagonisticOutputExclusion("c", 0, 2)
_SEPARATION = NetworkOutputTemporalSeparation("c", 2, 1, 2)
_CAP = NetworkPopulationCoactivationCap("c", 2)
_SILENCE = NetworkPopulationSilenceAfterCoactivation("c", 2, 2)
_INACTIVITY = NetworkPopulationInactivityBound("c", 3)

#: The spikes of the three outputs at each valid sample.
_Train = list[tuple[int, int, int]]

#: Text of the monitor, and the sample at which the replay finds the first violation.
_CONTRACTS: dict[str, tuple[str, Callable[[_Train], int | None]]] = {
    "two spikes in four samples": (
        compile_network_rate_bound_sva(_NETWORK, _RATE[0]),
        lambda train: replay_rate_bound_counterexample(train, _RATE[0]).first_violation_cycle,
    ),
    "one spike in three samples": (
        compile_network_rate_bound_sva(_NETWORK, _RATE[1]),
        lambda train: replay_rate_bound_counterexample(train, _RATE[1]).first_violation_cycle,
    ),
    "one sample of rest": (
        compile_network_refractory_sva(_NETWORK, _REST[0]),
        lambda train: replay_refractory_counterexample(train, _REST[0]).first_violation_cycle,
    ),
    "three samples of rest": (
        compile_network_refractory_sva(_NETWORK, _REST[1]),
        lambda train: replay_refractory_counterexample(train, _REST[1]).first_violation_cycle,
    ),
    "exclusion": (
        compile_network_antagonistic_exclusion_sva(_NETWORK, _EXCLUSION),
        lambda train: replay_antagonistic_counterexample(train, _EXCLUSION).first_violation_cycle,
    ),
    "separation": (
        compile_network_temporal_separation_sva(_NETWORK, _SEPARATION),
        lambda train: (
            replay_temporal_separation_counterexample(train, _SEPARATION).first_violation_cycle
        ),
    ),
    "at most two together": (
        compile_network_population_coactivation_sva(_NETWORK, _CAP),
        lambda train: (
            replay_population_coactivation_counterexample(train, _CAP).first_violation_cycle
        ),
    ),
    "silence after two together": (
        compile_network_population_silence_sva(_NETWORK, _SILENCE),
        lambda train: (
            replay_population_silence_counterexample(train, _SILENCE).first_violation_cycle
        ),
    ),
    "no silence of four samples": (
        compile_network_population_inactivity_sva(_NETWORK, _INACTIVITY),
        lambda train: (
            replay_population_inactivity_counterexample(train, _INACTIVITY).first_violation_cycle
        ),
    ),
}

#: Each row holds whether a new train starts, whether the sample is valid, and the spikes.
_BENCH = """module bench;
  reg clk = 0, rst_n = 0;
  reg [4:0] rows [0:{last}];
  reg [4:0] now = 0;
  integer i;
  {monitor} watch (.clk(clk), .rst_n(rst_n), .sample_valid(now[3]), .spike_out(now[2:0]));
  always #1 clk = ~clk;
  initial begin
    $readmemb("rows.txt", rows);
    for (i = 0; i <= {last}; i = i + 1) begin
      if (rows[i][4]) begin
        now = 0;
        @(negedge clk) rst_n = 0;
        @(negedge clk) rst_n = 1;
      end
      now = rows[i];
      $display("row %0d", i);
      @(negedge clk);
    end
    $finish(0);
  end
endmodule
"""


def _broken_rows(folder: Path, monitor: str, rows: list[str]) -> set[int]:
    """Return the rows at which the assertion of a monitor fails in a simulation."""
    # Icarus Verilog 12 reads no label before an assertion.
    text = monitor.partition("`ifndef YOSYS")[0].replace("a_c: assert", "assert")
    (folder / "monitor.sv").write_text(text, encoding="utf-8")
    module = text.partition("module ")[2].partition(" ")[0]
    bench = _BENCH.format(monitor=module, last=len(rows) - 1)
    (folder / "bench.sv").write_text(bench, encoding="utf-8")
    (folder / "rows.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
    limit = time_limit(120.0)
    build = ["iverilog", "-g2012", "-o", "bench.vvp", "bench.sv", "monitor.sv"]
    subprocess.run(build, cwd=folder, check=True, timeout=limit)
    run = subprocess.run(
        ["vvp", "-n", "bench.vvp"],
        cwd=folder,
        check=True,
        capture_output=True,
        text=True,
        timeout=limit,
    )
    row = -1
    broken = set()
    for line in run.stdout.splitlines():
        if line.startswith("row "):
            row = int(line.removeprefix("row "))
        elif line.startswith("ERROR: "):
            broken.add(row)
    return broken


@pytest.mark.skipif(shutil.which("iverilog") is None, reason="Icarus Verilog is not installed")
@pytest.mark.parametrize("contract", sorted(_CONTRACTS))
def test_the_monitor_and_the_replay_find_the_same_first_violation(
    contract: str, tmp_path: Path
) -> None:
    """Sixty random trains, with samples that are not valid between the others."""
    monitor, replay = _CONTRACTS[contract]
    draw = random.Random(contract)
    rows: list[str] = []
    expected: list[int | None] = []
    starts: list[int] = []
    for _ in range(60):
        density = draw.choice([0.1, 0.3, 0.6])
        train: _Train = []
        places: list[int] = []
        starts.append(len(rows))
        for sample in range(draw.randint(1, 25)):
            valid = draw.random() < 0.75
            low, middle, high = (int(draw.random() < density) for _ in range(3))
            if valid:
                train.append((low, middle, high))
                places.append(len(rows))
            rows.append(f"{sample == 0:d}{valid:d}{high}{middle}{low}")
        first = replay(train)
        expected.append(None if first is None else places[first])
    broken = _broken_rows(tmp_path, monitor, rows)
    ends = [*starts[1:], len(rows)]
    found = [
        min((row for row in broken if start <= row < end), default=None)
        for start, end in zip(starts, ends, strict=True)
    ]
    assert found == expected
    assert None in expected
    assert any(place is not None for place in expected)
