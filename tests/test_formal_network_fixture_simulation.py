# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — simulation of the network that the formal contracts are proven on

"""The network of the formal contracts keeps its equations for every width of its state."""

from __future__ import annotations

import random
import shutil
import subprocess
from pathlib import Path

import pytest

from sc_neurocore.formal import DenseLIFNetworkSpec, compile_dense_lif_fixture_rtl
from tools.host_limits import time_limit

#: One sample per entry: whether it is valid, and which inputs are active.
_Samples = list[tuple[bool, int]]

_BENCH = """module bench;
  reg clk = 0, rst_n = 0;
  reg [{inputs}:0] samples [0:{last}];
  reg [{inputs}:0] now = 0;
  wire [{outputs}-1:0] fired;
  integer i;
  net dut (.clk(clk), .rst_n(rst_n), .sample_valid(now[{inputs}]),
           .spike_in(now[{inputs}-1:0]), .spike_out(fired));
  always #1 clk = ~clk;
  initial begin
    $readmemb("samples.txt", samples);
    @(negedge clk) rst_n = 1;
    for (i = 0; i <= {last}; i = i + 1) begin
      now = samples[i];
      @(negedge clk) $display("%b", fired);
    end
    $finish(0);
  end
endmodule
"""


def _simulated(folder: Path, inputs: int, outputs: int, width: int, samples: _Samples) -> list[str]:
    """Return the outputs after each sample as Icarus Verilog computes them."""
    network = DenseLIFNetworkSpec("net", inputs, outputs, width)
    (folder / "net.sv").write_text(compile_dense_lif_fixture_rtl(network), encoding="utf-8")
    bench = _BENCH.format(inputs=inputs, outputs=outputs, last=len(samples) - 1)
    (folder / "bench.sv").write_text(bench, encoding="utf-8")
    rows = [f"{valid:d}{active:0{inputs}b}" for valid, active in samples]
    (folder / "samples.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
    limit = time_limit(120.0)
    build = ["iverilog", "-g2012", "-o", "bench.vvp", "bench.sv", "net.sv"]
    subprocess.run(build, cwd=folder, check=True, timeout=limit)
    run = subprocess.run(
        ["vvp", "-n", "bench.vvp"],
        cwd=folder,
        check=True,
        capture_output=True,
        text=True,
        timeout=limit,
    )
    return run.stdout.split()


def _computed(inputs: int, outputs: int, width: int, samples: _Samples) -> list[str]:
    """Return the outputs of the same network in whole numbers without a width."""
    threshold = 2 ** max(0, min(width - 2, 8))
    weight = max(1, threshold // inputs)
    leak = max(1, threshold // 8)
    potential = 0
    fired = []
    for valid, active in samples:
        spike = False
        if valid:
            potential = max(0, potential + active.bit_count() * weight - leak)
            spike = potential >= threshold
            potential = 0 if spike else potential
        fired.append(("1" if spike else "0") * outputs)
    return fired


@pytest.mark.skipif(shutil.which("iverilog") is None, reason="Icarus Verilog is not installed")
@pytest.mark.parametrize(
    ("inputs", "outputs", "width"),
    [(3, 2, 16), (3, 2, 10), (9, 1, 4), (20, 3, 5), (4, 1, 2), (2, 1, 1)],
)
def test_the_network_rests_without_input_and_keeps_its_equations(
    inputs: int, outputs: int, width: int, tmp_path: Path
) -> None:
    """A long silence brings no spike, and the inputs after it are added up without an overflow."""
    draw = random.Random(20261227)
    silence: _Samples = [(True, 0)] * 1100
    activity = [(draw.random() < 0.8, draw.getrandbits(inputs)) for _ in range(400)]
    samples = [*silence, *activity, *[(True, 2**inputs - 1)] * 20]
    fired = _simulated(tmp_path, inputs, outputs, width, samples)
    assert set(fired[: len(silence)]) == {"0" * outputs}
    assert fired == _computed(inputs, outputs, width, samples)
    assert "1" * outputs in fired
