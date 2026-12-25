# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests that Yosys runs the synthesis step of the ASIC flow
"""The synthesis step of the flow is started by its Makefile and run by Yosys.

The former step never wrote a netlist: its script was written in the language of Yosys and
started as Tcl. These cases write a complete flow, start ``make synth`` and read what the tool
left.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from sc_neurocore.asic_flow.asic_flow import (
    ASICFlowGenerator,
    DesignParams,
    PDKConfig,
    PDKType,
    SCASICOptimisationConfig,
)
from tests.test_asic_flow.cell_library import LIBRARY

pytestmark = pytest.mark.skipif(
    not all(shutil.which(tool) for tool in ("yosys", "make")), reason="Yosys and make are required"
)

#: Two products and two sums of which one is used at a time, a sum wider than its terms, and
#: a seed generator.
BANK = """\
module bank #(parameter W = 4) (
    input  logic           clk, rst_n, pick,
    input  logic [W-1:0]   a, b, c, d,
    output logic [2*W-1:0] total,
    output logic [3:0]     seed
);
  localparam [W-1:0] ZERO = 0;
  logic [31:0] wide;
  logic [2*W-1:0] product, sum;
  assign product = pick ? {ZERO, a} * {ZERO, b} : {ZERO, c} * {ZERO, d};
  assign sum = pick ? {ZERO, a} + {ZERO, c} : {ZERO, a} + {ZERO, d};
  assign wide = 32'(a) + 32'(b);
  seed_lfsr source (.clk(clk), .rst_n(rst_n), .value(seed));
  always_ff @(posedge clk or negedge rst_n)
    if (!rst_n) total <= '0;
    else total <= product ^ sum ^ wide[2*W-1:0];
endmodule

module seed_lfsr (input logic clk, rst_n, output logic [3:0] value);
  always_ff @(posedge clk or negedge rst_n)
    if (!rst_n) value <= 4'h1;
    else value <= {value[2:0], value[3] ^ value[2]};
endmodule
"""

PROOF = """\
read_verilog -sv bank.sv
hierarchy -top bank
proc
flatten
async2sync
design -stash golden
read_liberty -ignore_miss_func small.lib
read_verilog synth_bank.v
hierarchy -check -top bank
proc
flatten
async2sync
design -stash revised
design -copy-from golden -as golden bank
design -copy-from revised -as revised bank
miter -equiv -flatten golden revised proof
hierarchy -top proof
sat -verify -tempinduct -seq 1 -set-at 1 in_rst_n 0 -prove trigger 0 proof
"""


def _synthesise(
    folder: Path,
    sources: dict[str, str],
    optimisation: SCASICOptimisationConfig | None = None,
    *,
    library: str = "small.lib",
    excluded: tuple[str, ...] = (),
    environment: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Write the sources, a library and the flow of the module ``bank``; run its synthesis."""
    for name, text in {**sources, "small.lib": LIBRARY}.items():
        (folder / name).write_text(text, encoding="utf-8")
    pdk = replace(
        PDKConfig.from_pdk_type(PDKType.CUSTOM), liberty_file=library, excluded_cells=excluded
    )
    design = DesignParams(
        top_module="bank",
        rtl_files=list(sources),
        sc_optimisation=optimisation or SCASICOptimisationConfig(),
    )
    for name, text in ASICFlowGenerator().generate(pdk, design).to_dict().items():
        (folder / name).write_text(text, encoding="utf-8")
    inherited = {name: value for name, value in os.environ.items() if name != "PDK_ROOT"}
    return subprocess.run(
        ["make", "synth"],
        cwd=folder,
        env=inherited | (environment or {}),
        capture_output=True,
        text=True,
        timeout=240,
    )


def _cells(folder: Path) -> dict[str, list[str]]:
    """Return the types of the cells in each module of the written netlist."""
    netlist = json.loads((folder / "synth_bank.json").read_text(encoding="utf-8"))
    return {
        name: [cell["type"] for cell in module["cells"].values()]
        for name, module in netlist["modules"].items()
        if "blackbox" not in module["attributes"]
    }


def _proof(folder: Path) -> subprocess.CompletedProcess[str]:
    """Prove the written netlist equal to its RTL in every cycle after a reset."""
    (folder / "proof.ys").write_text(PROOF, encoding="utf-8")
    return subprocess.run(
        ["yosys", "-s", "proof.ys"], cwd=folder, capture_output=True, text=True, timeout=240
    )


@pytest.mark.parametrize("enabled", [True, False], ids=["optimised", "plain"])
def test_the_flow_synthesises_a_netlist_with_the_function_of_the_rtl(
    tmp_path: Path, enabled: bool
) -> None:
    """Write only cells of the library, prove them equal to the RTL, and see one fault."""
    ended = _synthesise(
        tmp_path,
        {"bank.sv": BANK},
        SCASICOptimisationConfig(
            share_stochastic_counters=enabled,
            reduce_constant_widths=enabled,
            preserve_lfsr_hierarchy=enabled,
        ),
    )
    assert ended.returncode == 0, ended.stdout[-2000:]
    assert (tmp_path / "logs/synth.log").read_text(encoding="utf-8") in ended.stdout

    cells = _cells(tmp_path)
    library = set(re.findall(r"cell\((\w+)\)", LIBRARY))
    assert {cell for module in cells.values() for cell in module} <= library | set(cells)
    proof = _proof(tmp_path)
    assert proof.returncode == 0, proof.stdout[-2000:]

    netlist = tmp_path / "synth_bank.v"
    text = netlist.read_text(encoding="utf-8")
    assert "inv_1 " in text
    netlist.write_text(text.replace("inv_1 ", "buf_1 ", 1), encoding="utf-8")
    assert "proof did fail" in _proof(tmp_path).stderr


def _area(printed: str) -> float:
    """Return the last area that Yosys states for the design."""
    return float(re.findall(r"Chip area for (?:top )?module .*: +([0-9.]+)", printed)[-1])


def _yosys_version() -> tuple[int, ...]:
    """Return the version of the Yosys that runs these tests."""
    printed = subprocess.run(["yosys", "-V"], capture_output=True, text=True, check=True).stdout
    found = re.match(r"Yosys (\d+)\.(\d+)", printed)
    assert found is not None, printed
    return tuple(int(part) for part in found.groups())


#: Circuits that need more cells without one of the general passes.
PASS_CIRCUITS = {
    "peepopt": """\
module bank (input logic clk, rst_n, input logic [2:0] pick, input logic [47:0] words,
             output logic [5:0] word);
  always_ff @(posedge clk or negedge rst_n)
    if (!rst_n) word <= '0;
    else word <= words[6*pick +: 6];
endmodule
""",
    "fsm": """\
module bank (input logic clk, rst_n, go, stop, output logic busy, last);
  localparam [7:0] IDLE = 8'h11, LOAD = 8'h2e, RUN = 8'h47, HOLD = 8'h9c, DONE = 8'hd3;
  logic [7:0] state;
  always_ff @(posedge clk or negedge rst_n)
    if (!rst_n) state <= IDLE;
    else case (state)
      IDLE: if (go) state <= LOAD;
      LOAD: state <= RUN;
      RUN: if (stop) state <= HOLD;
      HOLD: state <= DONE;
      default: state <= IDLE;
    endcase
  assign busy = state != IDLE;
  assign last = state == DONE;
endmodule
""",
    "alumacc": """\
module bank (input logic [7:0] a, b, output logic less, equal, output logic [7:0] difference);
  assign difference = a - b;
  assign less = a < b;
  assign equal = a == b;
endmodule
""",
}


@pytest.mark.skipif(
    shutil.which("yosys") is not None and _yosys_version() < (0, 49),
    reason="the general passes of older versions do not reach these circuits",
)
@pytest.mark.parametrize("name", list(PASS_CIRCUITS))
def test_a_general_pass_saves_area(tmp_path: Path, name: str) -> None:
    """Need more area for a circuit when one pass is taken out of the written script."""
    assert _synthesise(tmp_path, {"bank.sv": PASS_CIRCUITS[name]}).returncode == 0
    complete = _area((tmp_path / "logs/synth.log").read_text(encoding="utf-8"))
    script = (tmp_path / "synth.tcl").read_text(encoding="utf-8")
    assert script.count(f"\n{name}\n") == 1
    (tmp_path / "synth.tcl").write_text(script.replace(f"\n{name}\n", "\n"), encoding="utf-8")

    ended = subprocess.run(
        ["yosys", "-c", "synth.tcl"], cwd=tmp_path, capture_output=True, text=True, timeout=240
    )

    assert ended.returncode == 0, ended.stdout[-2000:]
    assert _area(ended.stdout) > complete


def test_a_long_temporary_folder_does_not_stop_the_mapping(tmp_path: Path) -> None:
    """Without a known terminal, the call of the mapping tool is longer than one line of it."""
    temporary = tmp_path / ("t" * 120)
    temporary.mkdir()
    terminal = {"TERM": "dumb", "COLUMNS": "80", "TMPDIR": str(temporary)}

    ended = _synthesise(tmp_path, {"bank.sv": BANK}, environment=terminal)

    assert ended.returncode == 0, ended.stdout[-2000:]
    assert (tmp_path / "synth_bank.v").is_file()


@pytest.mark.parametrize("setting", ["share_stochastic_counters", "reduce_constant_widths"])
def test_an_optimisation_saves_area(tmp_path: Path, setting: str) -> None:
    """Report a smaller area with the setting than without it, the others staying as they are."""
    areas = []
    for value in (True, False):
        folder = tmp_path / str(value)
        folder.mkdir()
        ended = _synthesise(
            folder,
            {"bank.sv": BANK.replace("parameter W = 4", "parameter W = 8")},
            replace(SCASICOptimisationConfig(), **{setting: value}),
        )
        assert ended.returncode == 0, ended.stdout[-2000:]
        areas.append(_area(ended.stdout))

    assert areas[0] < areas[1]


@pytest.mark.skipif(
    shutil.which("yosys") is not None and _yosys_version() < (0, 39),
    reason="older versions cannot leave out a register of the library",
)
def test_the_mapping_leaves_out_excluded_cells(tmp_path: Path) -> None:
    """Take other gates and registers when the process excludes those it would use."""
    source = (
        "module bank (input logic clk, rst_n, a, b, output logic q);\n"
        "  always_ff @(posedge clk or negedge rst_n)\n"
        "    if (!rst_n) q <= 1'b0; else q <= ~(a & b);\nendmodule\n"
    )
    assert _synthesise(tmp_path, {"bank.sv": source}).returncode == 0
    free = _cells(tmp_path)["bank"]

    ended = _synthesise(tmp_path, {"bank.sv": source}, excluded=("nand2_*", "dfrtp_1"))

    assert ended.returncode == 0, ended.stdout[-2000:]
    bound = _cells(tmp_path)["bank"]
    assert {"nand2_1", "dfrtp_1"} <= set(free)
    assert not {"nand2_1", "dfrtp_1"} & set(bound)
    assert "dfrtp_2" in bound


@pytest.mark.parametrize(
    ("preserved", "modules"),
    [(True, {"bank", "seed_lfsr"}), (False, {"bank"})],
    ids=["kept", "joined"],
)
def test_only_the_seed_generators_stay_modules(
    tmp_path: Path, preserved: bool, modules: set[str]
) -> None:
    """Join every module, and keep the seed generators apart when asked."""
    optimisation = SCASICOptimisationConfig(preserve_lfsr_hierarchy=preserved)
    joined = BANK.replace("seed_lfsr source", "holder source") + (
        "module holder (input logic clk, rst_n, output logic [3:0] value);\n"
        "  seed_lfsr inner (.clk(clk), .rst_n(rst_n), .value(value));\nendmodule\n"
    )

    assert _synthesise(tmp_path, {"bank.sv": joined}, optimisation).returncode == 0

    assert set(_cells(tmp_path)) == modules


def test_verilog_and_systemverilog_are_read_by_their_names(tmp_path: Path) -> None:
    """Let a Verilog file use a word that is reserved only in SystemVerilog."""
    ended = _synthesise(
        tmp_path,
        {
            "bank.sv": "module bank (input logic a, output logic q);\n"
            "  part inner (.a(a), .q(q));\nendmodule\n",
            "part.v": "module part (input a, output q);\n  wire bit;\n"
            "  assign bit = ~a;\n  assign q = bit;\nendmodule\n",
        },
    )

    assert ended.returncode == 0, ended.stdout[-2000:]
    assert _cells(tmp_path) == {"bank": ["inv_1"]}


def test_the_process_is_found_through_the_environment(tmp_path: Path) -> None:
    """Complete ``$PDK_ROOT`` where the script runs, and fail when it is not set."""
    sources = {
        "bank.sv": "module bank (input logic a, output logic q);\n  assign q = ~a;\nendmodule\n"
    }
    library = "$PDK_ROOT/small.lib"

    unset = _synthesise(tmp_path, sources, library=library)
    found = _synthesise(tmp_path, sources, library=library, environment={"PDK_ROOT": str(tmp_path)})

    assert unset.returncode != 0
    assert "PDK_ROOT" in unset.stdout
    assert found.returncode == 0, found.stdout[-2000:]
    assert _cells(tmp_path) == {"bank": ["inv_1"]}


def test_the_netlist_keeps_to_the_words_that_the_timing_tools_read(tmp_path: Path) -> None:
    """Write signed ports without the word, and keep a port that is called so."""
    source = """\
module bank (input logic signed [1:0] a, input logic \\signed , output logic signed [2:0] q);
  assign q = a + 3'sd1 + \\signed ;
endmodule
"""

    ended = _synthesise(tmp_path, {"bank.sv": source})

    assert ended.returncode == 0, ended.stdout[-2000:]
    netlist = (tmp_path / "synth_bank.v").read_text(encoding="utf-8")
    assert sorted(re.findall(r"^ *(?:input|output).*;", netlist, re.MULTILINE)) == [
        "  input [1:0] a;",
        "  input \\signed ;",
        "  output [2:0] q;",
    ]


def _started(body: str) -> str:
    """Return a module whose register has a start value."""
    return (
        "module bank (input logic clk, rst_n, d, output logic q);\n"
        f"  logic state = 1'b1;\n  {body}\n  assign q = state;\nendmodule\n"
    )


def test_a_start_value_beside_a_reset_is_accepted(tmp_path: Path) -> None:
    """Rely on the reset, which sets the register whatever it started with."""
    body = (
        "always_ff @(posedge clk or negedge rst_n)\n"
        "    if (!rst_n) state <= 1'b1; else if (d) state <= ~state;"
    )

    ended = _synthesise(tmp_path, {"bank.sv": _started(body)})

    assert ended.returncode == 0, ended.stdout[-2000:]


@pytest.mark.parametrize(
    ("source", "message"),
    [
        pytest.param("module bank (input logic a;\nendmodule\n", "syntax error", id="RTL"),
        pytest.param(
            "module other (input logic a);\nendmodule\n", "Module `bank' not found", id="top"
        ),
        pytest.param(
            _started("always_ff @(posedge clk) state <= state ^ d;"),
            "bank/q\n",
            id="start value",
        ),
        pytest.param(
            _started("always_ff @(negedge clk) if (rst_n) state <= d;"),
            "selection is not empty: @registers_without_reset",
            id="start value and enable",
        ),
        pytest.param(
            "module bank (input logic clk, rst_n, first, d, output logic q);\n"
            "  always_ff @(posedge clk or negedge rst_n)\n"
            "    if (!rst_n) q <= first; else q <= d;\nendmodule\n",
            "problems in 'check -assert'",
            id="no cell",
        ),
    ],
)
def test_a_failed_synthesis_fails_the_step(tmp_path: Path, source: str, message: str) -> None:
    """End ``make`` with an error, keep the reason in the log and write no netlist."""
    ended = _synthesise(tmp_path, {"bank.sv": source})

    assert ended.returncode != 0
    assert message in (tmp_path / "logs/synth.log").read_text(encoding="utf-8")
    assert not list(tmp_path.glob("synth_bank.*"))
