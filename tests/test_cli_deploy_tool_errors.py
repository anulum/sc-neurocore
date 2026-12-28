# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Deploy tool error tests

"""A failed synthesis or place and route is shown with the error the tool names."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from sc_neurocore.cli.commands.deploy import TARGET_CONFIGS, run_auto_synthesis
from tools.host_limits import time_limit

# 200 dependent steps between two registers take longer than the 83 ns of the
# 12 MHz that nextpnr asks for by default.
_SLOW = """
module slow(input wire clk, input wire d, output reg q);
    reg [399:0] held;
    wire [200:0] chain;
    assign chain[0] = d;
    genvar i;
    generate
        for (i = 0; i < 200; i = i + 1) begin : step
            assign chain[i + 1] = (chain[i] & held[2 * i]) ^ held[2 * i + 1];
        end
    endgenerate
    always @(posedge clk) begin
        held <= {held[398:0], d};
        q <= chain[200];
    end
endmodule
"""


def _flow(tmp_path: Path, source: str) -> bool:
    """Run the iCE40 flow on one Verilog file whose top module is ``slow``."""
    (tmp_path / "slow.v").write_text(source, encoding="utf-8")
    config = TARGET_CONFIGS["ice40"]
    return run_auto_synthesis(str(tmp_path), "ice40", "slow", config, sources=["slow.v"])


@pytest.mark.skipif(
    not all(shutil.which(tool) for tool in ("yosys", "nextpnr-ice40")),
    reason="Yosys and nextpnr-ice40 are required",
)
def test_a_missed_clock_is_named(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The reached and the wanted frequency are shown, and not the slack histogram."""
    assert not _flow(tmp_path, _SLOW)

    shown = capsys.readouterr().out.split("PnR failed", 1)[1].splitlines()[1:]
    assert len(shown) == 1
    assert "ERROR: Max frequency for clock" in shown[0] and "FAIL at 12.00 MHz" in shown[0]
    assert (tmp_path / "slow.json").is_file()


@pytest.mark.skipif(shutil.which("yosys") is None, reason="Yosys is required")
def test_a_source_error_is_named_with_its_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Yosys gives the file, the line and the reason."""
    assert not _flow(tmp_path, _SLOW.replace("endmodule", "endmodul"))

    shown = capsys.readouterr().out.split("Yosys synthesis failed:", 1)[1].splitlines()[1:]
    assert len(shown) == 1
    assert shown[0].strip().startswith("slow.v:") and "ERROR: syntax error" in shown[0]


def test_relative_tool_directories_reach_ice40_placement_and_packing(tmp_path: Path) -> None:
    """Run synthesis, placement and packing outside the tool lookup directory."""
    output = tmp_path / "output"
    output.mkdir()
    (output / "top.v").write_text("module top(input a,b,output y); assign y=a & b; endmodule\n")
    search = os.pathsep.join(os.path.relpath(p or ".", tmp_path) for p in os.get_exec_path())
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """from sc_neurocore.cli.commands.deploy import TARGET_CONFIGS, run_auto_synthesis
ok = run_auto_synthesis('output', 'ice40', 'top', TARGET_CONFIGS['ice40'], sources=['top.v'])
raise SystemExit(0 if ok else 1)
""",
        ],
        cwd=tmp_path,
        env=dict(
            os.environ, PATH=search, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src")
        ),
        capture_output=True,
        text=True,
        timeout=time_limit(90),
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "SB_LUT4" in (output / "top.json").read_text()
    assert ".device 8k" in (output / "top.asc").read_text()
    if shutil.which("icepack") is None:
        assert "Bitstream skipped (icepack not found)." in result.stdout
        assert not (output / "top.bin").exists()
    else:
        assert bytes.fromhex("7e aa 99 7e") in (output / "top.bin").read_bytes()
