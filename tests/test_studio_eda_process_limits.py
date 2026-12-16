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
from typing import Any, cast

import pytest
from pytest import MonkeyPatch

from sc_neurocore.studio import synthesis
from sc_neurocore.studio.synthesis import EdaProcessLimits, run_pnr, run_synthesis
from sc_neurocore.studio.synthesis_provenance import ToolStatusMap


def test_eda_process_limits_reject_non_positive_values() -> None:
    """Configured EDA process ceilings must be positive when present."""

    with pytest.raises(ValueError, match="CPU limit"):
        EdaProcessLimits(cpu_seconds=0)
    with pytest.raises(ValueError, match="memory limit"):
        EdaProcessLimits(address_space_bytes=0)


def test_run_synthesis_passes_posix_preexec_when_limits_are_configured(
    monkeypatch: MonkeyPatch,
) -> None:
    """Yosys invocation receives a POSIX pre-exec limiter on supported hosts."""

    captured_preexec: list[Any] = []

    def resolve_tool(name: str) -> str | None:
        assert name == "yosys"
        return "/bin/true"

    def fake_run(
        args: list[str],
        *,
        capture_output: bool,
        cwd: Path | None,
        shell: bool,
        text: bool,
        timeout: float,
        preexec_fn: Any | None = None,
    ) -> subprocess.CompletedProcess[str]:
        assert capture_output is True
        assert shell is False
        assert text is True
        assert timeout == 60
        captured_preexec.append(preexec_fn)
        script_path = Path(args[2])
        assert cwd == script_path.parent
        (script_path.parent / "design.json").write_text('{"modules": {}}', encoding="utf-8")
        return subprocess.CompletedProcess(args=args, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(synthesis, "_resolve_eda_tool", resolve_tool)
    monkeypatch.setattr(subprocess, "run", fake_run)

    result = run_synthesis(
        "module test(); endmodule",
        "ice40",
        process_limits=EdaProcessLimits(cpu_seconds=3.0, address_space_bytes=64 * 1024 * 1024),
        tool_status=cast(
            ToolStatusMap,
            {
                "yosys": {"available": True, "version": "Yosys test"},
                "nextpnr_ice40": {"available": False, "version": None},
            },
        ),
    )

    assert result["success"] is True
    assert len(captured_preexec) == 1
    if os.name == "posix":
        assert callable(captured_preexec[0])
    else:
        assert captured_preexec[0] is None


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
