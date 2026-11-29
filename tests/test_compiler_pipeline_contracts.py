# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for compiler pipeline contracts

"""Contracts for compiler pipeline filesystem, tool, and path boundaries."""

from __future__ import annotations

import os
import subprocess
import tempfile

import pytest
from _pytest.monkeypatch import MonkeyPatch

from sc_neurocore.compiler.pipeline import CompilerPipeline
from sc_neurocore.exceptions import SCCompilerError


def _fake_tool_path(tool_name: str) -> str:
    return os.path.join(os.sep, "toolchain", tool_name)


def test_compiler_pipeline_creates_nested_work_directory() -> None:
    """Create missing nested work directories during initialisation."""
    with tempfile.TemporaryDirectory() as tmp:
        work_dir = os.path.join(tmp, "sub", "dir")

        CompilerPipeline(work_dir=work_dir)

        assert os.path.isdir(work_dir)


def test_compiler_pipeline_fails_closed_when_circt_does_not_lower() -> None:
    """Fail closed with no fallback Verilog when circt-opt cannot lower input."""
    with tempfile.TemporaryDirectory() as tmp:
        pipeline = CompilerPipeline(work_dir=tmp)

        # Non-MLIR input: circt-opt (if installed) rejects it, and a missing
        # circt-opt raises FileNotFoundError; both fail closed with no Verilog.
        with pytest.raises(SCCompilerError, match="circt-opt --export-verilog failed"):
            pipeline.compile_mlir_to_verilog("module test();", output_name="no_stub")

        assert not os.path.exists(os.path.join(tmp, "no_stub.v"))


def test_compiler_pipeline_uses_real_circt_output(monkeypatch: MonkeyPatch) -> None:
    """Write lowered Verilog from circt-opt stdout while discarding the -o sink."""

    def fake_circt(
        cmd: list[str],
        check: bool,
        capture_output: bool,
        text: bool,
        timeout: float,
    ) -> subprocess.CompletedProcess[str]:
        assert check is True
        assert capture_output is True
        assert text is True
        assert timeout > 0.0
        assert cmd[0] == _fake_tool_path("circt-opt")
        assert cmd[1] == "--export-verilog"
        # The exported Verilog arrives on stdout; the -o sink is discarded.
        assert cmd[cmd.index("-o") + 1] == os.devnull
        return subprocess.CompletedProcess(
            cmd, 0, stdout="module real_lowered(); endmodule\n", stderr=""
        )

    with tempfile.TemporaryDirectory() as tmp:
        monkeypatch.setattr("shutil.which", _fake_tool_path)
        monkeypatch.setattr("subprocess.run", fake_circt)
        pipeline = CompilerPipeline(work_dir=tmp)

        verilog_path = pipeline.compile_mlir_to_verilog("module test();", output_name="real")

        with open(verilog_path, encoding="utf-8") as handle:
            lowered = handle.read()
        assert "module real_lowered" in lowered
        assert "Stub" not in lowered


def test_compiler_pipeline_rejects_empty_or_escaping_names() -> None:
    """Reject empty sanitised stems and paths escaping work_dir."""
    pipeline = CompilerPipeline(work_dir="/tmp/safe")

    with pytest.raises(ValueError, match="Invalid output name"):
        pipeline._sanitize_name("!!!")
    with pytest.raises(ValueError, match="Path escapes work_dir"):
        pipeline._validate_path("/etc/passwd")


def test_compiler_pipeline_resolve_tool_fails_for_missing_binary(
    monkeypatch: MonkeyPatch,
) -> None:
    """Tool resolution fails before constructing a subprocess command."""
    monkeypatch.setattr("shutil.which", lambda _tool: None)

    with pytest.raises(FileNotFoundError, match="circt-opt"):
        CompilerPipeline._resolve_tool("circt-opt")


def test_compiler_pipeline_rejects_sibling_work_directory_prefix() -> None:
    """Reject sibling directories sharing the same string prefix as work_dir."""
    with tempfile.TemporaryDirectory() as tmp:
        work_dir = os.path.join(tmp, "safe")
        sibling_path = os.path.join(tmp, "safe_sibling", "design.v")
        pipeline = CompilerPipeline(work_dir=work_dir)

        with pytest.raises(SCCompilerError, match="Path escapes work_dir"):
            pipeline._validate_path(sibling_path)


def test_compiler_pipeline_rejects_unknown_synthesis_target() -> None:
    """Reject unsupported Yosys FPGA synthesis targets."""
    with tempfile.TemporaryDirectory() as tmp:
        pipeline = CompilerPipeline(work_dir=tmp)
        verilog_path = os.path.join(tmp, "dummy.v")
        with open(verilog_path, "w", encoding="utf-8") as handle:
            handle.write("module dummy(); endmodule")

        with pytest.raises(ValueError, match="Unknown target FPGA"):
            pipeline.run_synthesis(verilog_path, target_fpga="nope")


def test_compiler_pipeline_deletes_stale_verilog_on_circt_failure(
    monkeypatch: MonkeyPatch,
) -> None:
    """A stale Verilog file from a prior run is removed when circt-opt fails."""

    def fake_circt(
        cmd: list[str],
        check: bool,
        capture_output: bool,
        text: bool,
        timeout: float,
    ) -> None:
        assert check is True
        assert timeout > 0.0
        raise subprocess.CalledProcessError(1, cmd)

    with tempfile.TemporaryDirectory() as tmp:
        monkeypatch.setattr("shutil.which", _fake_tool_path)
        monkeypatch.setattr("subprocess.run", fake_circt)
        pipeline = CompilerPipeline(work_dir=tmp)
        stale = os.path.join(pipeline.work_dir, "broken.v")
        with open(stale, "w", encoding="utf-8") as handle:
            handle.write("// stale output from a previous run\n")

        with pytest.raises(SCCompilerError, match="circt-opt --export-verilog failed"):
            pipeline.compile_mlir_to_verilog("module test();", output_name="broken")

        assert not os.path.exists(stale)


def test_compiler_pipeline_fails_closed_on_missing_yosys(
    monkeypatch: MonkeyPatch,
) -> None:
    """A missing yosys raises SCCompilerError and removes any stale JSON netlist."""

    def fake_yosys(cmd: list[str], check: bool, cwd: str, timeout: float) -> None:
        assert check is True
        assert cmd[0] == _fake_tool_path("yosys")
        assert cwd
        assert timeout > 0.0
        raise FileNotFoundError("yosys")

    with tempfile.TemporaryDirectory() as tmp:
        monkeypatch.setattr("shutil.which", _fake_tool_path)
        monkeypatch.setattr("subprocess.run", fake_yosys)
        pipeline = CompilerPipeline(work_dir=tmp)
        v_path = os.path.join(pipeline.work_dir, "design.v")
        stale_json = os.path.join(pipeline.work_dir, "design.json")
        with open(stale_json, "w", encoding="utf-8") as handle:
            handle.write('{"stale": true}')

        with pytest.raises(SCCompilerError, match="yosys synthesis failed"):
            pipeline.run_synthesis(v_path, target_fpga="ice40")

        assert not os.path.exists(stale_json)


def test_compiler_pipeline_fails_closed_on_failing_nextpnr(
    monkeypatch: MonkeyPatch,
) -> None:
    """A failing nextpnr raises SCCompilerError and removes any stale ASC artefact."""

    def fake_nextpnr(cmd: list[str], check: bool, cwd: str, timeout: float) -> None:
        assert check is True
        assert cmd[0] == _fake_tool_path("nextpnr-ice40")
        assert cwd
        assert timeout > 0.0
        raise subprocess.CalledProcessError(127, cmd)

    with tempfile.TemporaryDirectory() as tmp:
        monkeypatch.setattr("shutil.which", _fake_tool_path)
        monkeypatch.setattr("subprocess.run", fake_nextpnr)
        pipeline = CompilerPipeline(work_dir=tmp)
        json_path = os.path.join(pipeline.work_dir, "design.json")
        stale_asc = os.path.join(pipeline.work_dir, "design.asc")
        with open(stale_asc, "w", encoding="utf-8") as handle:
            handle.write("stale asc")

        with pytest.raises(SCCompilerError, match="nextpnr-ice40 failed"):
            pipeline.run_pnr(json_path, target_device="up5k")

        assert not os.path.exists(stale_asc)
