# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the wrapper examples in the integration guide

"""Follow the integration guide to its wrappers and simulate them beside the neuron."""

from __future__ import annotations

import contextlib
import re
from pathlib import Path
from typing import Any

import pytest

from tests.neuron_rtl_support import needs_icarus, simulate

GUIDE = Path(__file__).resolve().parents[1] / "docs" / "guides" / "soc_integration_guide.md"

_BENCH = """
module bench;
reg clk = 0, rst = 0, en = 0; reg signed [15:0] I_t = 16'sd512;
always #5 clk = !clk;
wire signed [15:0] plain, voted; wire plain_spike, spike, seu;
sc_lif neuron(.clk(clk), .rst(rst), .en(en), .I_t(I_t), %(inputs)s, .v_out(plain), .spike_out(plain_spike));
sc_lif_tmr dut(.clk(clk), .rst(rst), .en(en), .I_t(I_t), %(inputs)s, .v_voted(voted), .spike_out(spike), .seu_detected(seu));
integer spikes, differences;
initial begin
  spikes = 0; differences = 0;
  @(negedge clk) rst = 1; @(negedge clk) rst = 0; en = 1;
  repeat (200) @(negedge clk) begin
    spikes = spikes + plain_spike;
    if ({voted, spike, seu} !== {plain, plain_spike, 1'b0}) differences = differences + 1;
  end
  $display("%%0d %%0d", spikes, differences);
  $finish(0);
end
endmodule
"""


def _follow(directory: Path, *headings: str) -> dict[str, Any]:
    """Run the Python examples below the headings one after another in ``directory``."""
    names: dict[str, Any] = {}
    text = GUIDE.read_text(encoding="utf-8")
    with contextlib.chdir(directory):
        for heading in headings:
            section = text.split(f"\n## {heading}\n")[1].split("\n## ")[0]
            for block in re.findall(r"^```python\n(.*?)^```$", section, re.M | re.S):
                exec(compile(block, "guide", "exec"), names)
    return names


@pytest.fixture
def followed(tmp_path: Path) -> tuple[Path, dict[str, Any]]:
    """Return the folder with the files of the guide and the names of its session."""
    return tmp_path, _follow(
        tmp_path, "Bus Interface Generation", "Wrappers Around the Same Neuron"
    )


@needs_icarus
def test_the_redundant_neuron_of_the_guide_equals_its_neuron(
    followed: tuple[Path, dict[str, Any]],
) -> None:
    """The files of the guide elaborate together and agree on every clock."""
    directory, names = followed
    words = names["ports"].parameters
    inputs = ", ".join(f".{name}(16'd{word})" for name, word in words.items())
    sources = [(directory / name).read_text("utf-8") for name in ("sc_lif_tmr.v", "sc_lif.v")]
    (report,) = simulate(directory, _BENCH % {"inputs": inputs}, *sources)
    spikes, differences = map(int, report.split())
    assert differences == 0
    assert spikes > 10
