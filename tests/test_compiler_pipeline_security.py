# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Security and fail-closed tests for CompilerPipeline

"""Real-subprocess security witnesses for Yosys script isolation, PnR dispatch, and timeouts."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
import subprocess
from typing import Any

import pytest

from sc_neurocore.compiler.pipeline import CompilerPipeline
from sc_neurocore.exceptions import SCCompilerError
from tools.host_limits import time_limit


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
    pipeline = CompilerPipeline(work_dir=str(work_dir), timeout=time_limit(90))
    v_path = work_dir / "design.v"
    v_path.write_text(
        "module design(input x, output y); assign y = ~x; endmodule\n", encoding="utf-8"
    )
    json_path = pipeline.run_synthesis(str(v_path), target_fpga="xilinx")

    assert Path(json_path) == work_dir / "design.json"
    netlist = json.loads(Path(json_path).read_text(encoding="utf-8"))
    assert set(netlist["modules"]["design"]["ports"]) == {"x", "y"}
    ys_text = (work_dir / "design_synth.ys").read_text(encoding="utf-8")
    assert ys_text.splitlines() == [
        "read_verilog design.v",
        "synth_xilinx",
        "write_json design.json",
    ]


def test_run_synthesis_fails_closed_and_removes_stale_json(
    tmp_path: Path,
) -> None:
    """Missing, failing, or timed-out Yosys raises SCCompilerError and removes stale JSON."""
    work_dir = tmp_path / "work"
    pipeline_empty = CompilerPipeline(
        work_dir=str(work_dir), timeout=time_limit(30), tool_search_path=""
    )
    v_path = Path(pipeline_empty.work_dir) / "design.v"
    stale_json = Path(pipeline_empty.work_dir) / "design.json"
    v_path.write_text("module design(); endmodule\n", encoding="utf-8")

    # 1. Missing binary on search path.
    stale_json.write_text('{"stale": true}', encoding="utf-8")
    with pytest.raises(SCCompilerError, match="yosys"):
        pipeline_empty.run_synthesis(str(v_path), target_fpga="ice40")
    assert not stale_json.exists()

    # Yosys rejects an unfinished module before writing a netlist.
    v_path.write_text("module design(\n", encoding="utf-8")
    stale_json.write_text('{"stale": true}', encoding="utf-8")
    pipeline_fail = CompilerPipeline(work_dir=str(work_dir), timeout=time_limit(30))
    with pytest.raises(SCCompilerError, match="yosys") as exc_info:
        pipeline_fail.run_synthesis(str(v_path), target_fpga="ice40")
    assert isinstance(exc_info.value.__cause__, subprocess.CalledProcessError)
    assert not stale_json.exists()

    v_path.write_text("module design(); endmodule\n", encoding="utf-8")
    stale_json.write_text('{"stale": true}', encoding="utf-8")
    pipeline_slow = CompilerPipeline(
        work_dir=str(work_dir),
        timeout=1e-6,  # expires: stop a real synthesis before it writes a product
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
    pipeline = CompilerPipeline(work_dir=str(work_dir), timeout=time_limit(90))
    source = work_dir / "net.v"
    source.write_text("module net(input x, output y); assign y = ~x; endmodule\n", encoding="utf-8")
    for family, device, flag, output, suffix, part in [
        ("ice40", "hx8k", "--hx8k", "--asc", ".asc", ".device 8k"),
        ("ecp5", "ecp5-25k", "--25k", "--textcfg", ".config", ".device LFE5U-25F"),
    ]:
        path = pipeline.run_synthesis(str(source), target_fpga=family)
        with pytest.raises(SCCompilerError, match="Unknown target device"):
            pipeline.run_pnr(path, target_device="up5k --evil")
        product = Path(pipeline.run_pnr(path, target_device=device))
        assert product == source.with_suffix(suffix)
        assert part in product.read_text(encoding="utf-8").splitlines()

        # A real failed route reports the same command that selected the part.
        Path(path).write_text("invalid netlist", encoding="utf-8")
        with pytest.raises(SCCompilerError, match="nextpnr") as failure:
            pipeline.run_pnr(path, target_device=device)
        cause = failure.value.__cause__
        assert isinstance(cause, subprocess.CalledProcessError)
        assert Path(cause.cmd[0]).name == f"nextpnr-{family}"
        assert cause.cmd[1:] == [flag, "--json", "net.json", output, product.name]
        assert not product.exists()


def test_run_pnr_and_circt_fail_closed_and_remove_stale_outputs_on_timeout(
    tmp_path: Path,
) -> None:
    """Missing, failing, or timed-out nextpnr and circt-opt remove stale outputs and raise."""
    work_dir = tmp_path / "work"
    pipeline = CompilerPipeline(
        work_dir=str(work_dir),
        timeout=1e-6,  # expires: stop place and route and MLIR lowering at startup
    )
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
    stale_asc.write_text("stale asc", encoding="utf-8")
    with pytest.raises(SCCompilerError, match="nextpnr") as pnr_exc:
        pipeline.run_pnr(str(json_path), target_device="up5k")
    assert isinstance(pnr_exc.value.__cause__, subprocess.TimeoutExpired)
    assert not stale_asc.exists()

    # The general HDL job lacks CIRCT. Require the exact failure cause in
    # either environment and exercise the real deadline wherever it is installed.
    expected = subprocess.TimeoutExpired if shutil.which("circt-opt") else FileNotFoundError
    stale_v.write_text("// stale", encoding="utf-8")
    with pytest.raises(SCCompilerError, match="circt-opt") as circt_exc:
        pipeline.compile_mlir_to_verilog("hw.module @top() { hw.output }", output_name="top")
    assert isinstance(circt_exc.value.__cause__, expected)
    assert not stale_v.exists()
