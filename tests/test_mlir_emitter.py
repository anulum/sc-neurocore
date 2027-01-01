# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for MLIR Emitter

"""MLIR text of the emitter, and the bundle with and without a CIRCT tool on the host."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from sc_neurocore.compiler.mlir_emitter import MLIREmitter, MLIRNode, generate_mlir_bundle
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


def test_unchanged_bundle_keeps_both_files_and_damaged_bytes_are_replaced(tmp_path: Path) -> None:
    """Preserve both file dates on a repeat and compare the entire source and manifest."""
    emitter = MLIREmitter("repeat_gate")
    emitter.emit_and("%clk", "%rst")
    bundle = emitter.write_bundle(tmp_path)
    paths = (Path(bundle.mlir_path), Path(bundle.manifest_path))
    expected = {path: path.read_bytes() for path in paths}
    for path in paths:
        os.utime(path, (1_600_000_000, 1_600_000_000))
    stamps = [path.stat().st_mtime_ns for path in paths]

    assert emitter.write_bundle(tmp_path) == bundle
    assert [path.stat().st_mtime_ns for path in paths] == stamps
    for path in paths:
        path.write_bytes(expected[path] + b"\x00")
        assert emitter.write_bundle(tmp_path) == bundle
        assert {p: p.read_bytes() for p in paths} == expected


def test_unhandled_operation_cannot_enter_the_manifest(tmp_path: Path) -> None:
    """Refuse an unsupported intermediate node even if no output depends on it."""
    emitter = MLIREmitter("unsupported")
    emitter.nodes.append(MLIRNode("comb.or", ["%clk", "%rst"], emitter.get_wire(), {}))
    emitter.emit_xor("%clk", "%rst")
    out = tmp_path / "bundle"
    with pytest.raises(SCCompilerError, match=r"Unsupported MLIR operation.*comb\.or"):
        generate_mlir_bundle(emitter, out)
    assert not out.exists()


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
    assert [p.name for p in tmp_path.iterdir()] == ["safe_top.mlir"]
    assert (tmp_path / "safe_top.mlir").read_text(encoding="utf-8") == emitter.generate() + "\n"


def test_unavailable_tool_preserves_an_existing_bundle(tmp_path: Path) -> None:
    """A missing executable leaves the previous source and metadata intact on every platform."""
    emitter = MLIREmitter("reuse")
    emitter.emit_and("%clk", "%rst")
    emitter.write_bundle(tmp_path)
    original = {p.name: p.read_bytes() for p in tmp_path.iterdir()}

    emitter.emit_xor("%clk", "%rst")
    with pytest.raises(SCCompilerError, match="requires .* on PATH"):
        emitter.write_bundle(tmp_path, run_circt=True, circt_opt="no_such_circt_opt")
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == original


@pytest.mark.parametrize("blocked", ["kept.mlir", "mlir_bundle_manifest.json"])
def test_a_directory_in_place_of_a_file_preserves_the_other_files(
    tmp_path: Path, blocked: str
) -> None:
    """Refuse a destination conflict before replacing any previous output."""
    emitter = MLIREmitter("kept")
    emitter.emit_and("%clk", "%rst")
    emitter.write_bundle(tmp_path, run_circt=bool(_CIRCT_OPT))
    target = tmp_path / blocked
    target.unlink()
    target.mkdir()
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}
    with pytest.raises(IsADirectoryError):
        emitter.write_bundle(tmp_path)
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir() if p != target} == before
    emitter.emit_xor("%clk", "%rst")
    with pytest.raises(IsADirectoryError):
        emitter.write_bundle(tmp_path, run_circt=bool(_CIRCT_OPT))
    assert target.is_dir() and not list(target.iterdir())
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir() if p != target} == before


def _check_unavailable_circt(emitter: MLIREmitter, output: Path) -> None:
    """Require a diagnostic and the original files or the first failing input.

    Parameters
    ----------
    emitter : MLIREmitter
        Circuit whose export requires the missing executable.
    output : Path
        Destination of a fresh export or an existing bundle.
    """
    assert os.environ.get("SC_NEUROCORE_REQUIRE_CIRCT") != "1", "This job requires circt-opt"
    before = {p.name: p.read_bytes() for p in output.iterdir()} if output.is_dir() else {}
    with pytest.raises(SCCompilerError, match="requires 'circt-opt' on PATH"):
        emitter.write_bundle(output, run_circt=True)
    if before:
        assert {p.name: p.read_bytes() for p in output.iterdir()} == before
    else:
        source = output / f"{emitter.module_name}.mlir"
        assert list(output.iterdir()) == [source]
        assert source.read_text(encoding="utf-8") == emitter.generate() + "\n"


class _PrivatePipeline(MLIREmitter):
    """Run CIRCT dead-symbol elimination on an unreferenced private module."""

    def generate(self) -> str:
        """Eliminate the pipeline when it has no public top or users."""
        assert _CIRCT_OPT is not None
        private = super().generate().replace("hw.module @", "hw.module private @", 1)
        return subprocess.run(
            [_CIRCT_OPT, "--symbol-dce"],
            input=private,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.rstrip("\n")


def test_eliminated_top_never_counts_as_lowered_verilog(tmp_path: Path) -> None:
    """CIRCT can finish normally with just a banner after eliminating the last symbol."""
    emitter = (_PrivatePipeline if _CIRCT_OPT else MLIREmitter)("unused")
    emitter.emit_xor("%clk", "%rst")
    if _CIRCT_OPT is None:
        _check_unavailable_circt(emitter, tmp_path)
        return
    with pytest.raises(SCCompilerError, match="no Verilog module"):
        emitter.write_bundle(tmp_path, run_circt=True)
    source = tmp_path / "unused.mlir"
    assert list(tmp_path.iterdir()) == [source]
    assert "hw.module" not in source.read_text(encoding="utf-8")
    direct = subprocess.run(
        [_CIRCT_OPT, "--export-verilog", source.name, "-o", os.devnull],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "module " not in direct.stdout


class _ArithmeticPipeline(MLIREmitter):
    """Convert the emitted hardware to arithmetic MLIR with a real CIRCT pass."""

    def generate(self) -> str:
        """Return a valid circuit that needs arithmetic lowering before Verilog export."""
        assert _CIRCT_OPT is not None
        return subprocess.run(
            [_CIRCT_OPT, "--convert-comb-to-arith"],
            input=super().generate(),
            capture_output=True,
            text=True,
            check=True,
        ).stdout.rstrip("\n")


@pytest.mark.parametrize("stage", ["verify", "export"])
def test_a_tool_that_refuses_the_module_leaves_no_verilog(tmp_path: Path, stage: str) -> None:
    """Reproduce the failure with CIRCT on the retained source and compare diagnostics."""
    if stage == "verify":
        emitter = MLIREmitter("refused")
        emitter.emit_xor("%clk", "%undeclared")
        command = ["--verify-diagnostics"]
        reason = "circt-opt --verify-diagnostics rejected the emitted MLIR"
        diagnostic = "undeclared SSA value"
    else:
        emitter = (_ArithmeticPipeline if _CIRCT_OPT else MLIREmitter)("refused")
        emitter.emit_xor("%clk", "%rst")
        command = ["--export-verilog", "-o", os.devnull]
        reason = "circt-opt --export-verilog failed"
        diagnostic = "arith.xori"

    out = tmp_path / "bundle with spaces"
    if _CIRCT_OPT is None:
        _check_unavailable_circt(emitter, out)
        return
    with pytest.raises(SCCompilerError) as caught:
        generate_mlir_bundle(emitter, out, circt_opt=_CIRCT_OPT, run_circt=True)
    source = out / "refused.mlir"
    assert list(out.iterdir()) == [source]
    assert source.read_text(encoding="utf-8") == emitter.generate() + "\n"
    if stage == "export":
        subprocess.run(
            [_CIRCT_OPT, "--verify-diagnostics", source.name],
            cwd=out,
            capture_output=True,
            check=True,
        )
    result = subprocess.run(
        [_CIRCT_OPT, *command, source.name], cwd=out, capture_output=True, text=True, check=False
    )
    assert result.returncode != 0
    assert diagnostic in result.stderr
    assert str(caught.value) == f"{reason}:\n{result.stderr}"


def test_the_verilog_of_the_bundle_is_what_the_tool_printed(tmp_path: Path) -> None:
    """Compare every output with a fresh CIRCT export of the saved source."""
    emitter = MLIREmitter("kept")
    emitter.emit_xor("%clk", "%rst")
    out = tmp_path / "bundle with spaces"
    if _CIRCT_OPT is None:
        _check_unavailable_circt(emitter, out)
        return
    bundle = generate_mlir_bundle(emitter, out, circt_opt=_CIRCT_OPT, run_circt=True)
    assert {p.name for p in out.iterdir()} == {"kept.mlir", "kept.v", "mlir_bundle_manifest.json"}
    source = out / "kept.mlir"
    assert bundle.mlir_path == str(source)
    assert source.read_text(encoding="utf-8") == emitter.generate() + "\n"
    result = subprocess.run(
        [_CIRCT_OPT, "--export-verilog", source.name, "-o", os.devnull],
        cwd=out,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "module kept(" in result.stdout and "^" in result.stdout
    assert bundle.verilog_path is not None
    assert bundle.verilog_path == str(out / "kept.v")
    assert Path(bundle.verilog_path).read_text(encoding="utf-8") == result.stdout
    assert bundle.manifest_path == str(out / "mlir_bundle_manifest.json")
    manifest = json.loads(Path(bundle.manifest_path).read_text(encoding="utf-8"))
    assert manifest["mlir_path"] == bundle.mlir_path
    assert manifest["node_count"] == bundle.node_count == 1
    assert manifest["op_counts"] == bundle.op_counts == {"comb.xor": 1}
    assert manifest["circt"] == {
        "tool": _CIRCT_OPT,
        "tool_path": _CIRCT_OPT,
        "available": True,
        "executed": True,
    }
    assert manifest["claim_status"]["circt_lowering_executed"] is True
    assert manifest["claim_status"]["verilog_generated_from_mlir"] is True

    # A request to lower must run again even when the MLIR and manifest match.
    verilog = Path(bundle.verilog_path)
    verilog.unlink()
    assert emitter.write_bundle(out, circt_opt=_CIRCT_OPT, run_circt=True) == bundle
    assert verilog.read_text(encoding="utf-8") == result.stdout


def test_refused_rebuild_preserves_the_last_successful_lowering(tmp_path: Path) -> None:
    """Keep all three files together across refusals and replace them on success."""
    first = MLIREmitter("reuse")
    first.emit_xor("%clk", "%rst")
    first.write_bundle(tmp_path, run_circt=_CIRCT_OPT is not None)
    invalid = MLIREmitter("reuse")
    invalid.emit_xor("%clk", "%missing")
    if _CIRCT_OPT is None:
        assert {p.name for p in tmp_path.iterdir()} == {"reuse.mlir", "mlir_bundle_manifest.json"}
        _check_unavailable_circt(invalid, tmp_path)
        return
    original = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    assert set(original) == {"reuse.mlir", "reuse.v", "mlir_bundle_manifest.json"}

    unsupported = _ArithmeticPipeline("reuse")
    unsupported.emit_and("%clk", "%rst")
    for circuit, stage in [(invalid, "--verify-diagnostics"), (unsupported, "--export-verilog")]:
        with pytest.raises(SCCompilerError, match=stage):
            circuit.write_bundle(tmp_path, run_circt=True)
        assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == original

    next_design = MLIREmitter("reuse")
    next_design.emit_and("%clk", "%rst")
    bundle = next_design.write_bundle(tmp_path, run_circt=True)
    assert "&" in (tmp_path / "reuse.v").read_text(encoding="utf-8")
    assert "comb.and" in (tmp_path / "reuse.mlir").read_text(encoding="utf-8")
    assert json.loads(Path(bundle.manifest_path).read_text(encoding="utf-8"))["op_counts"] == {
        "comb.and": 1
    }


def test_bundle_run_circt_lowers_and_records_execution(tmp_path: Path) -> None:
    """``run_circt=True`` with circt-opt lowers to Verilog and records the run."""
    emitter = MLIREmitter("executed_top")
    lfsr_a = emitter.emit_lfsr(16, 0xACE1)
    lfsr_b = emitter.emit_lfsr(16, 0x1234)
    emitter.emit_and(lfsr_a, lfsr_b)
    if _CIRCT_OPT is None:
        _check_unavailable_circt(emitter, tmp_path)
        return

    bundle = generate_mlir_bundle(emitter, tmp_path, run_circt=True)

    assert bundle.verilog_path is not None
    verilog = Path(bundle.verilog_path)
    assert verilog.is_file()
    assert "module executed_top(" in verilog.read_text(encoding="utf-8")

    manifest = json.loads((tmp_path / "mlir_bundle_manifest.json").read_text(encoding="utf-8"))
    assert manifest["circt"]["executed"] is True
    assert manifest["claim_status"]["circt_lowering_executed"] is True
    assert manifest["claim_status"]["verilog_generated_from_mlir"] is True
