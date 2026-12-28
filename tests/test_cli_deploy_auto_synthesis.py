# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Synthesis started by deploy and compile

"""The open-source flow with the installed tools, and with some of them absent.

The search path of a test holds links to the programs that it names and nothing
else, so a missing program is missing for the command as well.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from sc_neurocore.cli.commands.deploy import TARGET_CONFIGS, run_auto_synthesis
from tests.cli_test_support import run_cli
from tests.nir_file_support import write_graph
from tests.tool_path_support import only_tools
from tools.host_limits import time_limit

_CELL = """module cell(input wire clk, input wire d, output reg q);
    always @(posedge clk) q <= ~d;
endmodule
"""
_FIXTURE = """module fixture(input wire clk, input wire d, output wire q);
    wire mid;
    cell first(.clk(clk), .d(d), .q(mid));
    cell second(.clk(clk), .d(mid), .q(q));
endmodule
"""


def _requires(*tools: str) -> pytest.MarkDecorator:
    """Skip a test where one of the programs is not installed."""
    missing = [tool for tool in tools if shutil.which(tool) is None]
    return pytest.mark.skipif(bool(missing), reason=f"not installed: {', '.join(missing)}")


def _design(folder: Path) -> Path:
    """Write a design of two modules in the layout of a deployment."""
    (folder / "hdl").mkdir(parents=True)
    (folder / "hdl" / "cell.v").write_text(_CELL, encoding="utf-8")
    (folder / "fixture.sv").write_text(_FIXTURE, encoding="utf-8")
    return folder


def _flow(folder: Path, *, timeout_s: float | None = None) -> bool:
    """Run the iCE40 flow on the design."""
    sources = ["hdl/cell.v", "fixture.sv"]
    config = TARGET_CONFIGS["ice40"]
    return run_auto_synthesis(
        str(folder), "ice40", "fixture", config, sources=sources, timeout_s=timeout_s
    )


def test_a_project_is_written_without_yosys(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The command names the next step for a computer that has the tools."""
    model = write_graph(tmp_path / "model.nir")
    project = tmp_path / "project"
    with only_tools(tmp_path / "tools"):
        assert run_cli("deploy", str(model), "--target", "ice40", "--output", str(project)) == 0
        assert not _flow(_design(tmp_path / "design"))
    printed = capsys.readouterr().out
    assert "Yosys not found. To synthesize manually:" in printed
    assert f"cd {project} && make synth" in printed


@_requires("yosys")
def test_the_generated_neuron_is_synthesised(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """With Yosys alone the deployment ends with the netlist and its size."""
    model = write_graph(tmp_path / "model.nir")
    project = tmp_path / "project"
    with only_tools(tmp_path / "tools", "yosys"):
        assert run_cli("deploy", str(model), "--target", "ice40", "--output", str(project)) == 0
    printed = capsys.readouterr().out
    assert "Synthesis succeeded" in printed
    assert "Place-and-route skipped (nextpnr-ice40 not found)" in printed
    assert (project / "sc_deploy_lif.json").is_file()


@_requires("yosys")
def test_the_size_of_the_circuit_is_shown(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The statistics of the design are printed without the modules of the library."""
    with only_tools(tmp_path / "tools", "yosys"):
        assert _flow(_design(tmp_path / "design"))
    lines = capsys.readouterr().out.splitlines()
    assert ["2", "SB_DFF"] in [sorted(line.split()) for line in lines]
    assert not [line for line in lines if "Generating RTLIL" in line or "SB_IO" in line]


@_requires("yosys")
def test_a_design_may_print_any_byte(tmp_path: Path) -> None:
    """Yosys repeats the text of ``$display`` in its log, whatever its encoding."""
    folder = _design(tmp_path / "design")
    printing = _FIXTURE.replace(
        "    wire mid;\n", '    wire mid;\n    initial $display("\\351");\n'
    )
    (folder / "fixture.sv").write_text(printing, encoding="utf-8")
    with only_tools(tmp_path / "tools", "yosys"):
        assert _flow(folder)
    assert (folder / "fixture.json").is_file()


@_requires("yosys", "nextpnr-ice40")
def test_a_hierarchical_design_is_placed_and_routed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A flattened hierarchy reaches nextpnr without Yosys 0.70 $scopeinfo cells.

    Left in, nextpnr 0.6 stops with "no BELs remaining to implement cell type
    '$scopeinfo'" and the run prints "PnR failed".
    """
    folder = _design(tmp_path / "design")
    with only_tools(tmp_path / "tools", "yosys", "nextpnr-ice40"):
        assert _flow(folder)
    printed = capsys.readouterr().out
    assert "PnR succeeded: fixture.asc" in printed
    assert "Bitstream skipped (icepack not found)" in printed
    netlist = json.loads((folder / "fixture.json").read_text(encoding="utf-8"))
    types = {c["type"] for m in netlist["modules"].values() for c in m.get("cells", {}).values()}
    assert "$scopeinfo" not in types


@_requires("yosys", "nextpnr-ice40", "icepack")
@pytest.mark.parametrize("obstructed", [False, True])
def test_the_packer_decides_about_the_bitstream(
    obstructed: bool, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A bitstream is measured, and one that cannot be written fails the flow."""
    folder = _design(tmp_path / "design")
    if obstructed:
        (folder / "fixture.bin").mkdir()
    with only_tools(tmp_path / "tools", "yosys", "nextpnr-ice40", "icepack"):
        assert _flow(folder) is not obstructed
    printed = capsys.readouterr().out
    assert ("  Bitstream: " in printed) is not obstructed
    assert ("Bitstream packing failed (icepack wrote no fixture.bin)" in printed) is obstructed


@_requires("yosys")
def test_a_tool_that_exceeds_the_limit_fails_the_flow(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The tool and the limit are named, and no traceback is shown."""
    with only_tools(tmp_path / "tools", "yosys"):
        design = _design(tmp_path / "design")
        assert not _flow(design, timeout_s=0.001)  # expires: the limit is the subject
    assert "yosys did not end within 0.001 s." in capsys.readouterr().out


@_requires("yosys")
@pytest.mark.parametrize("command", ["deploy", "compile"])
def test_a_flow_that_fails_fails_the_command(
    command: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Both commands that start the flow take the limit, and what they wrote is kept."""
    project = tmp_path / "project"
    arguments, kept = {
        "deploy": (("deploy", str(write_graph(tmp_path / "model.nir"))), "Makefile"),
        "compile": (
            ("compile", "dv/dt = -v + I", "--reset", "v = 0", "--synthesize"),
            "sc_equation_neuron.v",
        ),
    }[command]
    output = ("--target", "ice40", "--output", str(project))
    with only_tools(tmp_path / "tools", "yosys"):
        assert run_cli(*arguments, *output, "--timeout-seconds", "0.001") == 1
    printed = capsys.readouterr().out
    assert "yosys did not end within 0.001 s." in printed
    assert "Synthesis flow failed (errors above)" in printed
    assert "Yosys not found" not in printed
    assert (project / kept).is_file()


@pytest.mark.parametrize("command", ["deploy", "compile"])
def test_a_tool_that_cannot_be_started_fails_the_command(
    command: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A file with the name of Yosys that is no program is not the same as no Yosys."""
    project = tmp_path / "project"
    arguments = {
        "deploy": ("deploy", str(write_graph(tmp_path / "model.nir"))),
        "compile": ("compile", "dv/dt = -v + I", "--reset", "v = 0", "--synthesize"),
    }[command]
    with only_tools(tmp_path / "tools"):
        broken = tmp_path / "tools" / "yosys"
        broken.write_text("no program\n", encoding="utf-8")
        broken.chmod(0o755)
        assert run_cli(*arguments, "--target", "ice40", "--output", str(project)) == 1
    printed = capsys.readouterr().out
    assert f"  {broken} could not be started: Exec format error." in printed
    assert "Synthesis flow failed (errors above)" in printed
    assert "Yosys not found" not in printed


@pytest.mark.parametrize("seconds", ["0", "-1", "nan", "inf", "soon"])
def test_a_limit_that_is_no_time_is_refused(
    seconds: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """The command line is refused before anything is read or written."""
    with pytest.raises(SystemExit) as stopped:
        run_cli("deploy", "model.nir", "--timeout-seconds", seconds)
    assert stopped.value.code == 2
    assert "argument --timeout-seconds" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("target", "tools", "outputs"),
    [
        ("ice40", ("yosys", "nextpnr-ice40", "icepack"), ("fixture.asc", "fixture.bin")),
        ("ecp5", ("yosys", "nextpnr-ecp5", "ecppack"), ("fixture.config", "fixture.bit")),
    ],
)
def test_the_generated_makefile_builds_a_bitstream(
    target: str, tools: tuple[str, ...], outputs: tuple[str, ...], tmp_path: Path
) -> None:
    """``make bitstream`` builds a design of one's own with each family's own tools."""
    missing = [tool for tool in (*tools, "make") if shutil.which(tool) is None]
    if missing:
        pytest.skip(f"not installed: {', '.join(missing)}")
    model = write_graph(tmp_path / "model.nir")
    project = tmp_path / "project"
    with only_tools(tmp_path / "tools"):
        assert run_cli("deploy", str(model), "--target", target, "--output", str(project)) == 0
    (project / "hdl" / "cell.v").write_text(_CELL, encoding="utf-8")
    (project / "fixture.sv").write_text(_FIXTURE, encoding="utf-8")
    built = subprocess.run(
        ["make", "bitstream", "TOP=fixture", "VERILOG_FILES=hdl/cell.v fixture.sv"],
        cwd=project,
        capture_output=True,
        text=True,
        timeout=time_limit(600),
    )
    assert built.returncode == 0, built.stdout[-2000:] + built.stderr[-2000:]
    for name in outputs:
        assert (project / name).stat().st_size > 0, name
