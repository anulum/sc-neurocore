# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Security and fail-closed tests for CompilerPipeline

"""Real-subprocess security witnesses for Yosys script isolation, PnR dispatch, and timeouts."""

from __future__ import annotations

import os
from pathlib import Path
import stat
import subprocess
from typing import Any

import pytest

from sc_neurocore.compiler.pipeline import CompilerPipeline
from sc_neurocore.exceptions import SCCompilerError


def _write_executable(directory: Path, name: str, script_body: str) -> Path:
    """Create a real executable POSIX shell helper inside ``directory``."""
    tool = directory / name
    tool.write_text(f"#!/bin/sh\n{script_body}\n", encoding="utf-8")
    tool.chmod(stat.S_IRWXU)
    return tool


def test_constructor_rejects_invalid_timeout(tmp_path: Path) -> None:
    """Reject boolean, non-numeric, non-finite, or non-positive subprocess timeouts."""
    bad_values: tuple[Any, ...] = (0, 0.0, -5.0, float("nan"), float("inf"), True, "10")
    for bad in bad_values:
        with pytest.raises(SCCompilerError, match="timeout"):
            CompilerPipeline(work_dir=str(tmp_path), timeout=bad)


def test_run_synthesis_rejects_yosys_script_injection_filenames(tmp_path: Path) -> None:
    """Filenames containing Yosys command separators, shell escapes, or flags are refused."""
    pipeline = CompilerPipeline(work_dir=str(tmp_path))
    malicious_names = [
        "evil; ! touch pwned.v",
        "with spaces.v",
        "-leading_flag.v",
        "bad'quote.v",
        "bad$var.v",
        "design.json",
    ]
    for name in malicious_names:
        candidate = tmp_path / name
        candidate.write_text("module top(); endmodule\n", encoding="utf-8")
        with pytest.raises(SCCompilerError):
            pipeline.run_synthesis(str(candidate), target_fpga="ice40")

    # Passing work_dir itself (a directory) must also fail closed.
    with pytest.raises(SCCompilerError):
        pipeline.run_synthesis(str(tmp_path), target_fpga="ice40")


def test_run_synthesis_isolates_yosys_script_from_work_dir_metacharacters(
    tmp_path: Path,
) -> None:
    """Yosys scripts use safe relative paths under cwd so work_dir characters never enter .ys."""
    work_dir = tmp_path / "dir with space; ! echo pwned"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    capture_script = tmp_path / "captured.ys"
    capture_cwd = tmp_path / "captured.cwd"
    _write_executable(
        bin_dir,
        "yosys",
        f'pwd > "{capture_cwd}"\ncp "$2" "{capture_script}"\nprintf "{{}}" > design.json\n',
    )
    search_path = f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"

    pipeline = CompilerPipeline(work_dir=str(work_dir), tool_search_path=search_path)
    v_path = Path(pipeline.work_dir) / "design.v"
    v_path.write_text("module design(); endmodule\n", encoding="utf-8")

    json_path = pipeline.run_synthesis(str(v_path), target_fpga="xilinx")

    assert json_path == str(Path(pipeline.work_dir) / "design.json")
    assert Path(json_path).is_file()
    assert Path(capture_cwd).read_text(encoding="utf-8").strip() == pipeline.work_dir
    ys_text = capture_script.read_text(encoding="utf-8")
    assert ";" not in ys_text
    assert "!" not in ys_text
    assert pipeline.work_dir not in ys_text
    assert "read_verilog design.v" in ys_text
    assert "synth_xilinx" in ys_text
    assert "write_json design.json" in ys_text


def test_run_synthesis_fails_closed_and_removes_stale_json(
    tmp_path: Path,
) -> None:
    """Missing, failing, or timed-out Yosys raises SCCompilerError and removes stale JSON."""
    work_dir = tmp_path / "work"
    pipeline_empty = CompilerPipeline(work_dir=str(work_dir), timeout=0.1, tool_search_path="")
    v_path = Path(pipeline_empty.work_dir) / "design.v"
    stale_json = Path(pipeline_empty.work_dir) / "design.json"
    v_path.write_text("module design(); endmodule\n", encoding="utf-8")

    # 1. Missing binary on search path.
    stale_json.write_text('{"stale": true}', encoding="utf-8")
    with pytest.raises(SCCompilerError, match="yosys"):
        pipeline_empty.run_synthesis(str(v_path), target_fpga="ice40")
    assert not stale_json.exists()

    # 2. Non-zero exit code.
    bin_fail = tmp_path / "bin_fail"
    bin_fail.mkdir()
    _write_executable(bin_fail, "yosys", "exit 2")
    stale_json.write_text('{"stale": true}', encoding="utf-8")
    pipeline_fail = CompilerPipeline(
        work_dir=str(work_dir), timeout=0.1, tool_search_path=str(bin_fail)
    )
    with pytest.raises(SCCompilerError, match="yosys") as exc_info:
        pipeline_fail.run_synthesis(str(v_path), target_fpga="ice40")
    assert isinstance(exc_info.value.__cause__, subprocess.CalledProcessError)
    assert not stale_json.exists()

    # 3. Subprocess timeout.
    bin_slow = tmp_path / "bin_slow"
    bin_slow.mkdir()
    _write_executable(bin_slow, "yosys", "/bin/sleep 5")
    stale_json.write_text('{"stale": true}', encoding="utf-8")
    pipeline_slow = CompilerPipeline(
        work_dir=str(work_dir), timeout=0.1, tool_search_path=str(bin_slow)
    )
    with pytest.raises(SCCompilerError, match="yosys") as timeout_exc:
        pipeline_slow.run_synthesis(str(v_path), target_fpga="ice40")
    assert isinstance(timeout_exc.value.__cause__, subprocess.TimeoutExpired)
    assert not stale_json.exists()


def test_run_pnr_dispatches_target_device_and_rejects_unknown_device(
    tmp_path: Path,
) -> None:
    """PnR honours target_device across iCE40 and ECP5 and rejects unknown device labels."""
    work_dir = tmp_path / "work"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    args_log = tmp_path / "pnr_args.txt"
    _write_executable(
        bin_dir,
        "nextpnr-ice40",
        f'printf "ice40:%s\\n" "$*" >> "{args_log}"\nprintf "route" > "$5"\n',
    )
    _write_executable(
        bin_dir,
        "nextpnr-ecp5",
        f'printf "ecp5:%s\\n" "$*" >> "{args_log}"\nprintf "route" > "$5"\n',
    )
    pipeline = CompilerPipeline(work_dir=str(work_dir), tool_search_path=str(bin_dir))
    json_path = Path(pipeline.work_dir) / "net.json"
    json_path.write_text("{}", encoding="utf-8")

    with pytest.raises(SCCompilerError, match="Unknown target device"):
        pipeline.run_pnr(str(json_path), target_device="up5k --evil")

    asc_path = pipeline.run_pnr(str(json_path), target_device="hx8k")
    assert asc_path == str(Path(pipeline.work_dir) / "net.asc")

    cfg_path = pipeline.run_pnr(str(json_path), target_device="ecp5-25k")
    assert cfg_path == str(Path(pipeline.work_dir) / "net.config")

    lines = args_log.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("ice40:--hx8k --json ")
    assert "--up5k" not in lines[0]
    assert "--asc " in lines[0]
    assert lines[1].startswith("ecp5:--25k --json ")
    assert "--textcfg " in lines[1]


def test_run_pnr_and_circt_fail_closed_and_remove_stale_outputs_on_timeout(
    tmp_path: Path,
) -> None:
    """Missing, failing, or timed-out nextpnr and circt-opt remove stale outputs and raise."""
    work_dir = tmp_path / "work"
    pipeline = CompilerPipeline(work_dir=str(work_dir), timeout=0.1)
    json_path = Path(pipeline.work_dir) / "net.json"
    stale_asc = Path(pipeline.work_dir) / "net.asc"
    stale_v = Path(pipeline.work_dir) / "top.v"
    json_path.write_text("{}", encoding="utf-8")

    # Symlink escaping work_dir is refused.
    outside = tmp_path / "outside.json"
    outside.write_text("{}", encoding="utf-8")
    escaped_link = Path(pipeline.work_dir) / "escaped.json"
    escaped_link.symlink_to(outside)
    with pytest.raises(SCCompilerError, match="Path escapes work_dir"):
        pipeline.run_pnr(str(escaped_link), target_device="up5k")

    # Input colliding with output extension is refused cleanly.
    bad_input = Path(pipeline.work_dir) / "already.asc"
    bad_input.write_text("", encoding="utf-8")
    with pytest.raises(SCCompilerError, match="output path"):
        pipeline.run_pnr(str(bad_input), target_device="up5k")

    # Timed-out nextpnr deletes stale .asc and raises SCCompilerError.
    bin_slow = tmp_path / "bin_slow"
    bin_slow.mkdir()
    _write_executable(bin_slow, "nextpnr-ice40", "/bin/sleep 5")
    _write_executable(bin_slow, "circt-opt", "/bin/sleep 5")
    pipeline = CompilerPipeline(work_dir=str(work_dir), timeout=0.1, tool_search_path=str(bin_slow))

    stale_asc.write_text("stale asc", encoding="utf-8")
    with pytest.raises(SCCompilerError, match="nextpnr") as pnr_exc:
        pipeline.run_pnr(str(json_path), target_device="up5k")
    assert isinstance(pnr_exc.value.__cause__, subprocess.TimeoutExpired)
    assert not stale_asc.exists()

    # Timed-out circt-opt deletes stale .v and raises SCCompilerError.
    stale_v.write_text("// stale", encoding="utf-8")
    with pytest.raises(SCCompilerError, match="circt-opt") as circt_exc:
        pipeline.compile_mlir_to_verilog("hw.module @top() { hw.output }", output_name="top")
    assert isinstance(circt_exc.value.__cause__, subprocess.TimeoutExpired)
    assert not stale_v.exists()
