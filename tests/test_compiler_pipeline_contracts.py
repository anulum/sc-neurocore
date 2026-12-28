# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for compiler pipeline contracts

"""Contracts of the hardware compiler pipeline with the real CIRCT, Yosys and nextpnr."""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

import pytest

from sc_neurocore.compiler.pipeline import CompilerPipeline
from sc_neurocore.exceptions import SCCompilerError

#: One output that is the inverse of one input.
INVERTER = """
hw.module @inverter(in %x : i1, out y : i1) {
  %true = hw.constant true
  %not = comb.xor %x, %true : i1
  hw.output %not : i1
}
"""

Step = Callable[[CompilerPipeline, Path], str]


def _lower(pipeline: CompilerPipeline, work_dir: Path) -> str:
    """Lower text that is no MLIR."""
    return pipeline.compile_mlir_to_verilog("module test();", output_name="design")


def _synthesise(pipeline: CompilerPipeline, work_dir: Path) -> str:
    """Synthesise ``design.v`` of ``work_dir``."""
    return pipeline.run_synthesis(str(work_dir / "design.v"))


def _route(pipeline: CompilerPipeline, work_dir: Path) -> str:
    """Place and route ``design.json`` of ``work_dir``."""
    return pipeline.run_pnr(str(work_dir / "design.json"))


def test_a_nested_work_directory_is_made(tmp_path: Path) -> None:
    """The constructor makes each missing directory of the path."""
    CompilerPipeline(work_dir=str(tmp_path / "sub" / "dir"))
    assert (tmp_path / "sub" / "dir").is_dir()


def test_a_name_without_a_usable_character_is_refused(tmp_path: Path) -> None:
    """A stem of nothing but punctuation is refused before anything is written."""
    pipeline = CompilerPipeline(work_dir=str(tmp_path))
    with pytest.raises(SCCompilerError, match="Invalid output name: '!!!'"):
        pipeline.compile_mlir_to_verilog(INVERTER, output_name="!!!")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("step", [_synthesise, _route], ids=["synthesis", "place and route"])
@pytest.mark.parametrize("folder", ["safe_sibling", "elsewhere"])
def test_a_source_outside_the_work_directory_is_refused(
    tmp_path: Path, step: Step, folder: str
) -> None:
    """Neither another folder nor one whose name begins alike is part of the work directory."""
    pipeline = CompilerPipeline(work_dir=str(tmp_path / "safe"))
    outside = tmp_path / folder
    outside.mkdir()
    with pytest.raises(SCCompilerError, match="Path escapes work_dir"):
        step(pipeline, outside)
    assert list(outside.iterdir()) == []


def test_an_unknown_synthesis_target_is_refused(tmp_path: Path) -> None:
    """A family that Yosys has no flow for here is named in the refusal."""
    source = tmp_path / "design.v"
    source.write_text("module design(); endmodule\n", encoding="utf-8")
    with pytest.raises(SCCompilerError, match="Unknown target FPGA: 'nope'"):
        CompilerPipeline(work_dir=str(tmp_path)).run_synthesis(str(source), target_fpga="nope")


@pytest.mark.parametrize(
    ("step", "tool", "product"),
    [
        (_lower, "circt-opt", "design.v"),
        (_synthesise, "yosys", "design.json"),
        (_route, "nextpnr-ice40", "design.asc"),
    ],
    ids=["circt-opt", "yosys", "nextpnr"],
)
def test_a_missing_tool_leaves_no_former_product(
    tmp_path: Path, step: Step, tool: str, product: str
) -> None:
    """Where a tool is not installed, its step fails and the product of an earlier run is gone."""
    (tmp_path / "tools").mkdir()
    pipeline = CompilerPipeline(str(tmp_path / "work"), tool_search_path=str(tmp_path / "tools"))
    former = tmp_path / "work" / product
    former.write_text("from an earlier run", encoding="utf-8")
    with pytest.raises(SCCompilerError, match=tool) as failure:
        step(pipeline, tmp_path / "work")
    assert isinstance(failure.value.__cause__, FileNotFoundError)
    assert failure.value.__cause__.args == (tool,)
    assert not former.exists()


@pytest.mark.skipif(shutil.which("circt-opt") is None, reason="circt-opt is not installed")
def test_text_that_circt_rejects_leaves_no_former_verilog(tmp_path: Path) -> None:
    """A real refusal of ``circt-opt`` fails the step and removes the Verilog of an earlier run."""
    former = tmp_path / "design.v"
    former.write_text("// from an earlier run\n", encoding="utf-8")
    with pytest.raises(SCCompilerError, match="refusing to emit fallback Verilog") as failure:
        _lower(CompilerPipeline(work_dir=str(tmp_path)), tmp_path)
    assert isinstance(failure.value.__cause__, subprocess.CalledProcessError)
    assert not former.exists()


@pytest.mark.skipif(
    any(shutil.which(tool) is None for tool in ("circt-opt", "yosys", "nextpnr-ice40")),
    reason="needs circt-opt, yosys and nextpnr-ice40",
)
def test_a_circuit_goes_from_mlir_to_a_routed_device(tmp_path: Path) -> None:
    """Three real tools in turn make a routed iCE40 UP5K design out of an inverter."""
    pipeline = CompilerPipeline(work_dir=str(tmp_path))
    verilog = Path(pipeline.compile_mlir_to_verilog(INVERTER, output_name="inverter"))
    assert verilog == tmp_path / "inverter.v"
    assert "module inverter(" in verilog.read_text(encoding="utf-8")

    netlist = Path(pipeline.run_synthesis(str(verilog)))
    assert netlist == tmp_path / "inverter.json"
    top = json.loads(netlist.read_text(encoding="utf-8"))["modules"]["inverter"]
    assert {name: port["direction"] for name, port in top["ports"].items()} == {
        "x": "input",
        "y": "output",
    }
    assert [cell["type"] for cell in top["cells"].values()] == ["SB_LUT4"]

    routed = Path(pipeline.run_pnr(str(netlist)))
    assert routed == tmp_path / "inverter.asc"
    assert ".device 5k" in routed.read_text(encoding="utf-8").splitlines()
