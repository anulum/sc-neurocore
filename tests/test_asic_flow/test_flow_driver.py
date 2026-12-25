# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The shell driver of the ASIC flow

"""Start ``run_asic_flow.sh`` as a user does and read what the tools left."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import sc_neurocore
from sc_neurocore.asic_flow.asic_flow import PDKConfig, PDKType
from tests.test_asic_flow.cell_library import LIBRARY
from tests.test_asic_flow.layout_support import process_files, yosys_version

DRIVER = Path(sc_neurocore.__file__).parent / "hdl_gen/openroad_flow/run_asic_flow.sh"

needs_synthesis = pytest.mark.skipif(
    not all(shutil.which(tool) for tool in ("yosys", "make")), reason="Yosys and make are required"
)

COUNTER = """\
module counter (input clk, rst_n, step, output reg [2:0] count);
  always @(posedge clk or negedge rst_n)
    if (!rst_n) count <= 0;
    else count <= count + step;
endmodule
"""


def _start(
    folder: Path,
    *arguments: str,
    pdk_root: str | None,
    limit: int = 240,
    python: str = sys.executable,
) -> subprocess.CompletedProcess[str]:
    """Run the driver in ``folder``."""
    environment = {name: value for name, value in os.environ.items() if name != "PDK_ROOT"}
    if pdk_root is not None:
        environment["PDK_ROOT"] = pdk_root
    return subprocess.run(
        ["bash", str(DRIVER), *arguments],
        cwd=folder,
        env=environment | {"PYTHON": python},
        capture_output=True,
        text=True,
        timeout=limit,
    )


@pytest.fixture
def small_process(tmp_path: Path) -> str:
    """Return a process folder that holds a small test library where GF180MCU keeps its own."""
    folder = tmp_path / "pdk"
    library = Path(
        PDKConfig.from_pdk_type(PDKType.GF180MCU).with_pdk_root(str(folder)).liberty_file
    )
    library.parent.mkdir(parents=True)
    library.write_text(LIBRARY, encoding="utf-8")
    return str(folder)


@needs_synthesis
@pytest.mark.skipif(
    shutil.which("yosys") is not None and yosys_version() < (0, 39),
    reason="older versions cannot leave out a cell of the process",
)
def test_a_named_design_reaches_its_netlist(tmp_path: Path, small_process: str) -> None:
    """Source, top module, process and clock are those of the command line."""
    (tmp_path / "half.v").write_text(COUNTER, encoding="utf-8")
    (tmp_path / "top.sv").write_text(
        "module pair (input logic clk, rst_n, a, output logic [2:0] x, y);\n"
        "  counter one (clk, rst_n, a, x);\n  counter two (clk, rst_n, x[2], y);\nendmodule\n",
        encoding="utf-8",
    )
    sources = ("--target", "half.v", "--target", "top.sv", "--top", "pair")
    ended = _start(
        tmp_path, *sources, "--process", "gf180mcu", "--clock-mhz", "12.5", pdk_root=small_process
    )
    assert ended.returncode == 0, ended.stdout[-2000:] + ended.stderr
    folder = tmp_path / "build/asic/pair"
    assert ended.stdout.splitlines()[-1].endswith("the results are in build/asic/pair")
    netlist = json.loads((folder / "synth_pair.json").read_text(encoding="utf-8"))
    cells = [cell["type"] for cell in netlist["modules"]["pair"]["cells"].values()]
    assert sum(cell.startswith("dfrtp") for cell in cells) == 6
    assert set(cells) <= set(re.findall(r"cell\((\w+)\)", LIBRARY))
    design = json.loads((folder / "asic_flow_manifest.json").read_text(encoding="utf-8"))["design"]
    assert design["clock_period_ns"] == 80.0
    assert design["rtl_files"] == [str(tmp_path / "half.v"), str(tmp_path / "top.sv")]


@needs_synthesis
def test_a_failed_step_fails_the_driver(tmp_path: Path, small_process: str) -> None:
    """Yosys refuses a start value without a reset; the driver does not report results."""
    (tmp_path / "bad.v").write_text(
        "module bad (input clk, d, output reg q);\n  initial q = 1;\n"
        "  always @(posedge clk) q <= d;\nendmodule\n",
        encoding="utf-8",
    )
    ended = _start(
        tmp_path,
        *("--target", "bad.v", "--top", "bad", "--process", "gf180mcu", "--output", "out"),
        pdk_root=small_process,
    )
    assert ended.returncode != 0
    assert "results" not in ended.stdout
    log = (tmp_path / "out/logs/synth.log").read_text(encoding="utf-8")
    assert "ERROR: Assertion failed: selection is not empty: @registers_without_reset" in log
    assert not (tmp_path / "out/synth_bad.v").exists()


@pytest.mark.parametrize(
    ("arguments", "reason"),
    [
        (["--docker"], "unknown option or step '--docker'"),
        (["other.sv"], "unknown option or step 'other.sv'"),
        (["--output"], "--output needs a value"),
        (["--target", "x.v"], "--target needs the name of the top module"),
        (["--top", "x"], "--top needs the sources of the design"),
        (["--process", "tsmc28"], "--process is sky130 or gf180mcu, got 'tsmc28'"),
        (["--clock-mhz", "fast"], "--clock-mhz needs a positive number, got 'fast'"),
        (["--clock-mhz", "0.0"], "--clock-mhz needs a positive number, got '0.0'"),
        (["--clock-mhz", "-5"], "--clock-mhz needs a positive number, got '-5'"),
        (["--target", "x.v", "--top", "x"], "no such source: "),
    ],
)
def test_a_wrong_command_is_refused_before_anything_is_written(
    tmp_path: Path, arguments: list[str], reason: str
) -> None:
    """The reason is on the error channel."""
    ended = _start(tmp_path, *arguments, pdk_root=str(tmp_path))
    assert ended.returncode in (1, 2)
    assert reason in ended.stderr
    assert not list(tmp_path.iterdir())


def test_the_named_interpreter_writes_the_scripts(tmp_path: Path) -> None:
    """A user whose package lies in another environment names its interpreter."""
    folder = tmp_path / "work"
    folder.mkdir()
    interpreter = tmp_path / "interpreter"
    interpreter.write_text(f'#!/bin/sh\ntouch "$0.used"\nexec "{sys.executable}" "$@"\n', "utf-8")
    interpreter.chmod(0o700)
    ended = _start(
        folder, "--target", "x.v", "--top", "x", pdk_root=str(tmp_path), python=str(interpreter)
    )
    assert "no such source: " in ended.stderr
    assert (tmp_path / "interpreter.used").exists()


def test_a_module_in_the_working_folder_is_not_imported(tmp_path: Path) -> None:
    """A file such as ``dataclasses.py`` beside the design does not replace the library's."""
    (tmp_path / "dataclasses.py").write_text("raise SystemExit('taken from the folder')\n", "utf-8")
    ended = _start(tmp_path, "--target", "x.v", "--top", "x", pdk_root=str(tmp_path))
    assert "taken from the folder" not in ended.stderr
    assert "no such source: " in ended.stderr


def test_the_process_folder_has_to_be_named(tmp_path: Path) -> None:
    """No library stands in for a missing process."""
    ended = _start(tmp_path, pdk_root=None)
    assert (ended.returncode, ended.stdout) == (2, "")
    assert "PDK_ROOT does not name the folder" in ended.stderr
    assert not list(tmp_path.iterdir())


def test_the_help_names_every_option_and_step(tmp_path: Path) -> None:
    """The text comes from the script; the page has a row for each option."""
    said = _start(tmp_path, "--help", pdk_root=None)
    assert said.returncode == 0
    options = set(re.findall(r"^  (--[a-z-]+) ", said.stdout, re.M))
    assert options == {"--target", "--top", "--process", "--clock-mhz", "--output"}
    page = (Path(__file__).resolve().parents[2] / "docs/api/hdl_gen.md").read_text(encoding="utf-8")
    assert set(re.findall(r"^\| `(--[a-z-]+) ", page, re.M)) == options


@pytest.mark.parametrize("process", [PDKType.SKY130, PDKType.GF180MCU])
def test_the_safety_monitor_reaches_its_timing(tmp_path: Path, process: PDKType) -> None:
    """Without a source, the monitor of the package goes through the real process."""
    process_files(process)
    ended = _start(
        tmp_path,
        *("--process", process.value, "--clock-mhz", "20", "sta"),
        pdk_root=os.environ["PDK_ROOT"],
        limit=1500,
    )
    assert ended.returncode == 0, ended.stdout[-3000:] + ended.stderr
    folder = tmp_path / "build/asic/neuro_safe_monitor"
    netlist = (folder / "neuro_safe_monitor_final.v").read_text(encoding="utf-8")
    assert len(re.findall(r"^\s*(?:sky130_fd_sc_hd__df|gf180mcu\S+__df)", netlist, re.M)) == 23
    assert "slack" in (folder / "timing_neuro_safe_monitor.txt").read_text(encoding="utf-8")
