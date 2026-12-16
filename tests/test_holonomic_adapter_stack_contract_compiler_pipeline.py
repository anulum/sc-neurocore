# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Focused free-test suite (compiler_pipeline) from former test_holonomic_adapter_stack_contract.py

"""Tests of the compiler pipeline behind the holonomic adapter stack."""

from __future__ import annotations

from pathlib import Path

import pytest
import subprocess
from sc_neurocore.compiler.pipeline import (
    CompilerPipeline,
)


def test_compiler_pipeline_invokes_real_lowering(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The pipeline runs CIRCT, Yosys and nextpnr in turn."""

    def fake_tool(
        cmd: list[str],
        check: bool,
        capture_output: bool = False,
        text: bool = False,
        cwd: str | None = None,
        timeout: float | None = None,
    ) -> subprocess.CompletedProcess[str]:
        assert check is True
        assert timeout is not None and timeout > 0.0
        if cmd[0] == "circt-opt":
            # compile_mlir_to_verilog runs circt-opt --export-verilog and captures
            # the exported Verilog from stdout (the -o sink is discarded).
            assert "--export-verilog" in cmd
            return subprocess.CompletedProcess(
                cmd, 0, stdout="module test(); endmodule\n", stderr=""
            )
        if cmd[0] == "yosys":
            assert "-s" in cmd
            (tmp_path / "test.json").write_text("{}", encoding="utf-8")
            assert cwd == pipeline.work_dir
        elif cmd[0] == "nextpnr-ice40":
            assert "--json" in cmd
            assert "--asc" in cmd
            (tmp_path / cmd[-1]).write_text(".device 5k", encoding="utf-8")
            assert cwd == pipeline.work_dir
        else:
            raise AssertionError(f"unexpected tool command: {cmd}")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr("subprocess.run", fake_tool)
    # The hardened pipeline resolves each tool via ``shutil.which`` before invoking
    # it; on a runner without the EDA toolchain (e.g. CI, which ships no firtool)
    # resolution raises before the mocked ``subprocess.run`` is reached. Stub
    # resolution to the bare tool name so the command-construction contract below
    # is still exercised and ``fake_tool`` matches on ``cmd[0]``.
    monkeypatch.setattr(CompilerPipeline, "_resolve_tool", staticmethod(lambda name: name))
    pipeline = CompilerPipeline(work_dir=str(tmp_path))
    mlir = "hw.module @test() { hw.output }"
    v_path = pipeline.compile_mlir_to_verilog(mlir, "test")
    assert v_path.endswith(".v")
    json_path = pipeline.run_synthesis(v_path)
    assert json_path.endswith(".json")
    asc_path = pipeline.run_pnr(json_path)
    assert asc_path.endswith(".asc")
