# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Studio EDA process-limit contracts

"""Contract tests for Studio EDA child-process resource ceilings."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from sc_neurocore.studio.synthesis import EdaProcessLimits, run_pnr, run_synthesis


def test_eda_process_limits_reject_non_positive_values() -> None:
    """Configured EDA process ceilings must be positive when present."""

    with pytest.raises(ValueError, match="CPU limit"):
        EdaProcessLimits(cpu_seconds=0)
    with pytest.raises(ValueError, match="memory limit"):
        EdaProcessLimits(address_space_bytes=0)


@pytest.mark.skipif(
    os.name != "posix" or shutil.which("yosys") is None,
    reason="needs POSIX process limits and Yosys",
)
def test_run_synthesis_applies_the_configured_limits_to_the_real_yosys() -> None:
    """The configured address-space ceiling reaches the Yosys process.

    The same small design synthesises with no limits and with a generous CPU
    ceiling. With a 16 MiB address-space ceiling the real Yosys cannot load its
    libraries, so synthesis fails and reports no resources: the ceiling was
    applied to the child process and not to this one.
    """
    source = (
        "module top(input wire clk, input wire a, output reg y);\n"
        "  always @(posedge clk) y <= ~a;\n"
        "endmodule\n"
    )
    assert run_synthesis(source, "ice40")["success"] is True
    generous = EdaProcessLimits(cpu_seconds=60.0)
    assert run_synthesis(source, "ice40", process_limits=generous)["success"] is True
    tight = EdaProcessLimits(address_space_bytes=16 * 1024 * 1024)
    limited = run_synthesis(source, "ice40", process_limits=tight)
    assert limited["success"] is False
    assert "resources" not in limited


@pytest.mark.skipif(
    os.name != "posix" or shutil.which("yosys") is None or shutil.which("nextpnr-ice40") is None,
    reason="needs POSIX process limits, Yosys and nextpnr-ice40",
)
def test_run_pnr_applies_the_configured_limits_to_the_real_router(tmp_path: Path) -> None:
    """The configured address-space ceiling reaches the router process.

    A real iCE40 netlist routes with no limits and with a generous CPU ceiling.
    With a 64 MiB address-space ceiling the real router cannot load its device
    database, so the route fails and leaves no routed design: the ceiling was
    applied to the child process and not to this one.
    """
    (tmp_path / "top.v").write_text(
        "module top(input wire clk, input wire a, output reg y);\n"
        "  always @(posedge clk) y <= ~a;\n"
        "endmodule\n",
        encoding="utf-8",
    )
    subprocess.run(
        ["yosys", "-q", "-p", "read_verilog top.v; synth_ice40 -top top; write_json design.json"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    netlist = str(tmp_path / "design.json")
    folders = {name: tmp_path / name for name in ("open", "cpu", "memory")}
    for folder in folders.values():
        folder.mkdir()
    assert run_pnr(netlist, "ice40", output_dir=folders["open"])["success"] is True
    generous = EdaProcessLimits(cpu_seconds=60.0)
    assert run_pnr(netlist, "ice40", process_limits=generous, output_dir=folders["cpu"])["success"]
    tight = EdaProcessLimits(address_space_bytes=64 * 1024 * 1024)
    limited = run_pnr(netlist, "ice40", process_limits=tight, output_dir=folders["memory"])
    assert limited["success"] is False
    assert not (folders["memory"] / "design.asc").exists()
