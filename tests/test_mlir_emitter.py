# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for MLIR Emitter

"""MLIR text of the emitter, and the bundle with and without a CIRCT tool on the host."""

import json
import os
import shutil
from pathlib import Path

import pytest

from sc_neurocore.compiler.mlir_emitter import MLIREmitter, generate_mlir_bundle
from sc_neurocore.exceptions import SCCompilerError

_CIRCT_OPT = shutil.which("circt-opt")


def test_mlir_emitter_basic() -> None:
    """A pipeline of generators, a product and a selection has an operation for each."""
    emitter = MLIREmitter("sc_neuron")

    # Simulate a small SC circuit: (X AND Y) MUX Z
    # Using LFSRs as sources
    lfsr1 = emitter.emit_lfsr(16, 0xACE1)
    lfsr2 = emitter.emit_lfsr(16, 0x1234)
    lfsr3 = emitter.emit_lfsr(16, 0x5678)

    and_node = emitter.emit_and(lfsr1, lfsr2)
    mux_node = emitter.emit_mux(lfsr3, and_node, lfsr1)

    mlir = emitter.generate()

    assert "hw.module @sc_neuron" in mlir
    assert "comb.and" in mlir
    assert "comb.mux" in mlir
    assert "hw.instance" in mlir
    assert "hw.output" in mlir


def test_mlir_emitter_emits_xor_operation() -> None:
    """The exclusive or has an operation of its own."""
    emitter = MLIREmitter("test_xor")
    lhs_and_rhs = emitter.emit_and("in1", "in2")

    emitter.emit_xor(lhs_and_rhs, "in1")

    assert "comb.xor" in emitter.generate()


def test_mlir_emitter_emits_mux_operation() -> None:
    """The selection has an operation of its own."""
    emitter = MLIREmitter("test_mux")

    emitter.emit_mux("cond", "t", "f")

    assert "comb.mux" in emitter.generate()


def test_mlir_emitter_empty_pipeline_drives_typed_false_constant() -> None:
    """An empty MLIR pipeline still emits a typed false constant output."""
    mlir = MLIREmitter("empty_pipeline").generate()

    assert "%c0_i1 = hw.constant false" in mlir
    assert "hw.output %c0_i1 : i1" in mlir


def test_mlir_bundle_writes_manifest(tmp_path: Path) -> None:
    """Without a tool the bundle holds the module and claims no Verilog."""
    emitter = MLIREmitter("native_sc_top")
    lhs = emitter.emit_lfsr(8, 0x5A)
    rhs = emitter.emit_lfsr(8, 0xC3)
    emitter.emit_and(lhs, rhs)

    bundle = generate_mlir_bundle(emitter, tmp_path, circt_opt="definitely_missing_circt_opt")

    assert bundle.module_name == "native_sc_top"
    assert bundle.node_count == 3
    assert bundle.op_counts == {"comb.and": 1, "hw.instance": 2}
    assert bundle.circt_opt_path is None
    assert bundle.verilog_path is None
    assert bundle.to_dict()["module_name"] == "native_sc_top"
    assert (tmp_path / "native_sc_top.mlir").is_file()
    assert (tmp_path / "mlir_bundle_manifest.json").is_file()

    manifest = json.loads((tmp_path / "mlir_bundle_manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema"] == "sc-neurocore.mlir_bundle_manifest.v1"
    assert manifest["circt"]["available"] is False
    assert manifest["circt"]["executed"] is False
    assert manifest["claim_status"]["circt_lowering_executed"] is False
    assert manifest["claim_status"]["verilog_generated_from_mlir"] is False


def test_mlir_bundle_rejects_unsafe_module_name(tmp_path: Path) -> None:
    """A name that no hardware language takes is refused."""
    emitter = MLIREmitter("native-sc/top")
    emitter.emit_and("%lhs", "%rhs")

    with pytest.raises(ValueError, match="Invalid module name"):
        generate_mlir_bundle(emitter, tmp_path)


def test_write_bundle_run_circt_without_tool_fails_closed(tmp_path: Path) -> None:
    """``run_circt=True`` with no circt-opt fails closed rather than faking it."""
    emitter = MLIREmitter("safe_top")
    emitter.emit_xor("%a", "%b")

    with pytest.raises(SCCompilerError, match="requires .* on PATH"):
        emitter.write_bundle(tmp_path, circt_opt="no_such_circt_opt", run_circt=True)


def _tool(folder: Path, *, verify: int, export: int) -> str:
    """Write a program that a host may have under the name of the CIRCT tool.

    Parameters
    ----------
    folder : Path
        An existing directory of the test.
    verify : int
        Exit status when it is asked to check a module.
    export : int
        Exit status when it is asked for Verilog.

    Returns
    -------
    str
        Its path. It prints one line of Verilog, and on the error stream what it was asked for.
        It is a command file on Windows, which starts no shell script by its first line.
    """
    if os.name == "nt":
        program = folder / "circt-opt.cmd"
        program.write_text(
            "@echo off\n"
            "echo asked for %1>&2\n"
            f'if "%1"=="--verify-diagnostics" exit /b {verify}\n'
            "echo module from_the_tool;\n"
            f"exit /b {export}\n",
            encoding="utf-8",
        )
    else:
        program = folder / "circt-opt"
        program.write_text(
            "#!/bin/sh\n"
            'echo "asked for $1" >&2\n'
            f'[ "$1" = --verify-diagnostics ] && exit {verify}\n'
            "echo 'module from_the_tool;'\n"
            f"exit {export}\n",
            encoding="utf-8",
        )
        program.chmod(0o755)
    return str(program)


@pytest.mark.parametrize(
    ("verify", "export", "reason"),
    [
        (1, 0, "circt-opt --verify-diagnostics rejected the emitted MLIR:\nasked for --verify"),
        (0, 1, "circt-opt --export-verilog failed:\nasked for --export-verilog"),
    ],
    ids=["verify", "export"],
)
def test_a_tool_that_refuses_the_module_leaves_no_verilog(
    tmp_path: Path, verify: int, export: int, reason: str
) -> None:
    """The caller reads what the tool said, and no file claims a lowering."""
    emitter = MLIREmitter("refused")
    emitter.emit_xor("%a", "%b")
    tool = _tool(tmp_path, verify=verify, export=export)
    with pytest.raises(SCCompilerError) as caught:
        generate_mlir_bundle(emitter, tmp_path / "bundle", circt_opt=tool, run_circt=True)
    assert str(caught.value).startswith(reason)
    assert [path.name for path in (tmp_path / "bundle").iterdir()] == ["refused.mlir"]


def test_the_verilog_of_the_bundle_is_what_the_tool_printed(tmp_path: Path) -> None:
    """The bundle keeps the output unchanged and names the program that made it."""
    emitter = MLIREmitter("kept")
    emitter.emit_xor("%a", "%b")
    tool = _tool(tmp_path, verify=0, export=0)
    bundle = generate_mlir_bundle(emitter, tmp_path / "bundle", circt_opt=tool, run_circt=True)
    assert bundle.verilog_path == str(tmp_path / "bundle" / "kept.v")
    assert Path(bundle.verilog_path).read_text(encoding="utf-8") == "module from_the_tool;\n"
    manifest = json.loads(Path(bundle.manifest_path).read_text(encoding="utf-8"))
    assert manifest["circt"] == {
        "tool": tool,
        "tool_path": tool,
        "available": True,
        "executed": True,
    }


@pytest.mark.skipif(_CIRCT_OPT is None, reason="circt-opt not installed")
def test_bundle_run_circt_lowers_and_records_execution(tmp_path: Path) -> None:
    """``run_circt=True`` with circt-opt lowers to Verilog and records the run."""
    emitter = MLIREmitter("executed_top")
    lfsr_a = emitter.emit_lfsr(16, 0xACE1)
    lfsr_b = emitter.emit_lfsr(16, 0x1234)
    emitter.emit_and(lfsr_a, lfsr_b)

    bundle = generate_mlir_bundle(emitter, tmp_path, run_circt=True)

    assert bundle.verilog_path is not None
    verilog = Path(bundle.verilog_path)
    assert verilog.is_file()
    assert "module executed_top(" in verilog.read_text(encoding="utf-8")

    manifest = json.loads((tmp_path / "mlir_bundle_manifest.json").read_text(encoding="utf-8"))
    assert manifest["circt"]["executed"] is True
    assert manifest["claim_status"]["circt_lowering_executed"] is True
    assert manifest["claim_status"]["verilog_generated_from_mlir"] is True
