# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The frequency the Studio reports for a routed design

"""The frequency place and route reports, compared with the router's own report.

nextpnr writes the frequency every clock reaches into a JSON report. The Studio
reads the same figures from the router's log, so the report is an independent
witness for the number and for the clock that sets it.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from sc_neurocore.studio.synthesis import run_pnr

pytestmark = pytest.mark.skipif(
    shutil.which("yosys") is None or shutil.which("nextpnr-ice40") is None,
    reason="needs Yosys and nextpnr-ice40",
)


def _routed(folder: Path, source: str) -> tuple[str, dict[str, dict[str, float]]]:
    """Return a netlist of the real Yosys and the clocks of the real router's report."""
    (folder / "top.v").write_text(source, encoding="utf-8")
    script = "read_verilog top.v; synth_ice40 -top top; write_json design.json"
    subprocess.run(["yosys", "-q", "-p", script], cwd=folder, check=True, capture_output=True)
    subprocess.run(
        ["nextpnr-ice40", "--up5k", "--package", "sg48", "--json", "design.json"]
        + ["--report", "report.json"],
        cwd=folder,
        check=True,
        capture_output=True,
    )
    clocks: dict[str, dict[str, float]] = json.loads((folder / "report.json").read_text())["fmax"]
    return str(folder / "design.json"), clocks


@pytest.mark.parametrize("quick", ["a_quick", "z_quick"])
def test_the_slowest_clock_sets_the_reported_frequency(tmp_path: Path, quick: str) -> None:
    """A design with two clocks runs as fast as the slower one, whatever they are called.

    Parameters
    ----------
    tmp_path : Path
        Folder for the netlist and the router's own report.
    quick : str
        Name of the quick clock; the router lists the clocks by a hash of the name.
    """
    netlist, clocks = _routed(
        tmp_path,
        f"module top(input wire {quick}, input wire slow, input wire d,\n"
        "           output reg q1, output reg q2);\n"
        "  reg r1; reg [23:0] c;\n"
        f"  always @(posedge {quick}) begin r1 <= d; q1 <= r1; end\n"
        "  always @(posedge slow) begin c <= c * 24'd7919 + {23'd0, d}; q2 <= ^c; end\n"
        "endmodule\n",
    )
    reached = {name.split("$")[0]: clock["achieved"] for name, clock in clocks.items()}
    assert set(reached) == {quick, "slow"}
    assert reached["slow"] < reached[quick]
    result = run_pnr(netlist, "ice40")
    assert result["success"] is True
    assert result["max_freq_mhz"] == pytest.approx(reached["slow"], abs=0.005)
    assert result["critical_path"].startswith("Info: Critical path report for clock 'slow$")


def test_a_design_without_a_clock_has_no_frequency(tmp_path: Path) -> None:
    """Pure logic has a longest path and no clock that could be too quick for it."""
    netlist, clocks = _routed(
        tmp_path, "module top(input wire a, output wire y); assign y = a; endmodule\n"
    )
    assert clocks == {}
    result = run_pnr(netlist, "ice40")
    assert result["success"] is True
    assert result["max_freq_mhz"] is None
    assert "cross-domain path '<async>' -> '<async>'" in result["critical_path"]
