# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the layout step with OpenROAD and the open processes

"""Take a design from its source to a routed layout with the files of the real processes.

The tests need Yosys, OpenROAD and OpenSTA, and the process files below ``PDK_ROOT``.
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
from dataclasses import replace
from itertools import pairwise
from pathlib import Path

import pytest

from sc_neurocore.asic_flow.asic_flow import (
    ASICFlowGenerator,
    DesignParams,
    FloorplanGenerator,
    PDKConfig,
    PDKType,
    PhysicalRules,
)
from tests.test_asic_flow.layout_support import BANK, Layout, bank_design, process_files
from tools.asic_flow_record import CASES, REPOSITORY, Case, RunFailed, problems, run, scripts
from tools.host_limits import time_limit


def _rules(pdk: PDKConfig) -> PhysicalRules:
    """Return the layout rules, which both open processes have."""
    assert pdk.physical_rules is not None
    return pdk.physical_rules


def _bundle(folder: Path, pdk: PDKConfig, asked: DesignParams | None = None) -> DesignParams:
    """Write the source and the flow of ``bank``, as asked for or as the other tests have it."""
    design = asked or bank_design()
    (folder / "bank.sv").write_text(BANK, encoding="utf-8")
    for name, text in ASICFlowGenerator().generate(pdk, design).to_dict().items():
        (folder / name).write_text(text, encoding="utf-8")
    return design


def _make(folder: Path, step: str, *done: str) -> subprocess.CompletedProcess[str]:
    """Run one step of the Makefile after those that are already done."""
    skipped = [word for name in done for word in ("-o", name)]
    return subprocess.run(
        ["make", step, "THREADS=4", *skipped],
        cwd=folder,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=time_limit(1200),
    )


def _cells(netlist: str) -> dict[str, tuple[str, dict[str, str]]]:
    """Return each cell of a netlist with its type and the nets at its pins."""
    found = re.findall(r"^ (\w+) (\S+) \((\..*?)\);$", netlist, re.MULTILINE | re.DOTALL)
    return {
        name: (kind, dict(re.findall(r"\.(\w+)\(([^)]*)\)", pins))) for kind, name, pins in found
    }


def _capacitance_of_the_wires(spef: Path) -> float:
    """Return the sum over all nets in picofarads, whatever unit the file has."""
    text = spef.read_text(encoding="utf-8")
    unit = re.search(r"^\*C_UNIT 1 (PF|FF)$", text, re.MULTILINE)
    assert unit is not None
    nets = re.findall(r"^\*D_NET \S+ (\S+)", text, re.MULTILINE)
    return sum(map(float, nets)) * {"PF": 1.0, "FF": 1e-3}[unit[1]]


def test_the_routed_design_is_equal_and_meets_its_limits(layout: Layout) -> None:
    """Judge the routed design with its own wires and prove it equal to the synthesised one."""
    record = layout.record
    assert problems(record, layout.case, layout.source.parent) == []
    layout_and_timing, proof, *_ = record["steps"]
    assert layout_and_timing.startswith("make sta ")
    assert proof == "yosys -s lec.ys"
    values = dict(line.split() for line in record["timing_report"])
    # Sixteen registers with data and reset, and the eight outputs that change
    assert int(values["checked_endpoints"]) == 40


def test_the_record_names_every_file_of_the_process(layout: Layout) -> None:
    """Keep the digest of each file that a script names, whatever quotes stand around it."""
    process = layout.pdk
    rules = process.physical_rules
    assert rules is not None and rules.rule_deck is not None and rules.comparison_deck is not None
    read = {
        process.liberty_file,
        process.lef_file,
        process.tech_lef,
        rules.cell_masks,
        rules.layer_map,
        rules.rule_deck.script,
        rules.comparison_deck.script,
        rules.comparison_deck.cell_circuits,
    }
    root = Path(os.environ["PDK_ROOT"])
    names = {path.removeprefix("$PDK_ROOT/") for path in read}
    recorded = layout.record["process_files"]
    # The script knows two places for the rules of the extraction and takes the first that is there
    extraction = {name for name in recorded if "openrcx" in name}
    assert extraction
    assert set(recorded) - extraction == names
    for name, digest in recorded.items():
        assert digest == hashlib.sha256((root / name).read_bytes()).hexdigest()


def test_a_source_that_no_tool_reads_leaves_no_record(tmp_path: Path) -> None:
    """Name the step that failed and the log that says why."""
    process_files(PDKType.SKY130)
    source = tmp_path / "bank.sv"
    source.write_text(BANK.replace("endmodule", ""), encoding="utf-8")
    folder = tmp_path / "run"
    folder.mkdir()

    with pytest.raises(RunFailed, match=r"^make sta .*THREADS=1 ended with 2; see .*step0\.log$"):
        run(
            Case(PDKType.SKY130, Path("bank.sv"), bank_design()),
            source,
            folder,
            threads=1,
            pdk_root=Path(os.environ["PDK_ROOT"]),
        )

    assert "syntax error" in (folder / "step0.log").read_text(encoding="utf-8")


def test_the_clock_passes_only_buffers_made_for_it(layout: Layout) -> None:
    """Follow the clock from its port: every cell on the way is a clock buffer."""
    folder, rules = layout.folder, _rules(layout.pdk)
    cells = _cells((folder / "bank_final.v").read_text(encoding="utf-8"))
    buffers = {rules.clock_root_buffer, *rules.clock_buffers}
    # Both libraries begin the name of a flip-flop so: dfrtp and dfstp, dffrnq and dffsnq
    registers = {name for name, (kind, _) in cells.items() if "__df" in kind}
    reached: set[str] = set()
    nets, seen = ["clk"], {"clk"}
    while nets:
        net = nets.pop()
        for name, (kind, pins) in cells.items():
            if net not in pins.values() or name in reached:
                continue
            reached.add(name)
            if name in registers:
                continue
            outputs = set(pins.values()) - seen
            # A cell without an output only balances the load of a branch
            assert kind in buffers or not outputs, (name, kind)
            nets += outputs
            seen |= outputs
    assert len(registers) == 16
    assert registers < reached
    assert buffers & {cells[name][0] for name in reached}


def test_the_wires_have_one_set_of_tracks(layout: Layout) -> None:
    """Take the tracks that the process states, or else those of its technology LEF, never both."""
    routed = (layout.folder / "bank_final.def").read_text(encoding="utf-8")
    grid = re.search(r"^UNITS DISTANCE MICRONS (\d+) ;$", routed, re.MULTILINE)
    assert grid is not None
    steps = int(grid[1])
    lines = re.findall(
        r"^TRACKS ([XY]) (\d+) DO \d+ STEP (\d+) LAYER (\S+) ;$", routed, re.MULTILINE
    )
    found = {(axis, layer): (int(first), int(pitch)) for axis, first, pitch, layer in lines}
    assert len(found) == len(lines) > 0
    stated = {
        (axis, track.layer): (round(track.offset_um * steps), round(track.pitch_um * steps))
        for track in _rules(layout.pdk).tracks
        for axis in "XY"
    }
    assert found == (stated or found)


def test_the_trunk_of_the_clock_lies_in_the_layers_for_the_clock(layout: Layout) -> None:
    """Take the net behind the root buffer along both sides of the die in these layers."""
    lowest = _rules(layout.pdk).clock_layers[0]
    above = f"{lowest[:-1]}{int(lowest[-1]) + 1}"
    routes = (layout.folder / "route_bank.guide").read_text(encoding="utf-8")
    ways = dict(re.findall(r"^(\S+)\n\(\n(.*?)^\)$", routes, re.MULTILINE | re.DOTALL))
    used = {line.split()[4] for line in ways["clknet_0_clk"].splitlines()}
    assert {lowest, above} <= used


def _rows_with_open_ends(routed: str, end_cap: str) -> list[str]:
    """Name each row of a DEF file whose first and last fixed cell is not the stated one.

    The cell on the left begins with the row, and the one on the right ends with it: both are
    of one kind, so one width fits all of them.
    """
    fixed = re.findall(r"^ *- \S+ (\S+) .*\+ FIXED \( (\d+) (\d+) \)", routed, re.MULTILINE)
    rows = re.findall(
        r"^ROW (\S+) \S+ (\d+) (\d+) \w+ DO (\d+) BY 1 STEP (\d+) 0 ;$", routed, re.MULTILINE
    )
    assert rows
    faults, widths = [], set()
    for name, left, bottom, sites, step in rows:
        cells = sorted((int(x), kind) for kind, x, y in fixed if y == bottom)
        if len(cells) < 2 or cells[0] != (int(left), end_cap) or cells[-1][1] != end_cap:
            faults.append(name)
        else:
            widths.add(int(left) + int(sites) * int(step) - cells[-1][0])
    assert len(widths) < 2
    return faults


def test_every_row_is_closed_at_both_ends(layout: Layout) -> None:
    """Begin and end each row of cells with the cell that the process has for it."""
    routed = (layout.folder / "bank_final.def").read_text(encoding="utf-8")
    assert _rows_with_open_ends(routed, _rules(layout.pdk).end_cap) == []


def _crossings_without_a_way_up(routed: str, net: str, layers: list[str]) -> list[str]:
    """Name the crossings of a supply net where one layer has no vias up to the next of ``layers``.

    The rails and every second layer of straps run along the other side than their neighbours,
    so each wire of one crosses each wire of the next.
    """
    spans = {
        name: (lower, upper)
        for name, lower, upper in re.findall(
            r"^ *- (\S+) \+ VIARULE .*? \+ LAYERS (\S+) \S+ (\S+) ", routed, re.MULTILINE
        )
    }
    supplies = routed.partition("\nSPECIALNETS ")[2].partition("\nEND SPECIALNETS")[0]
    wiring = re.split(r"^ *- ", supplies, flags=re.MULTILINE)
    shapes = next(text for text in wiring if text.startswith(f"{net} "))
    wires = re.findall(
        r"(\S+) \d+ \+ SHAPE (?:STRIPE|FOLLOWPIN) \( (\d+) (\d+) \) \( (\d+) (\d+) \)", shapes
    )
    vias = {(x, y, *spans[name]) for x, y, name in re.findall(r"\( (\d+) (\d+) \) (\w+)", shapes)}
    faults = []
    for lower, upper in pairwise(layers):
        upright = {
            (layer, x) for layer, x, _, end, _ in wires if layer in (lower, upper) and x == end
        }
        level = {
            (layer, y) for layer, _, y, _, end in wires if layer in (lower, upper) and y == end
        }
        crossings = [(x, y) for a, x in upright for b, y in level if a != b]
        assert crossings
        for x, y in crossings:
            reached = {lower}
            while (
                more := {top for a, b, low, top in vias if (a, b) == (x, y) and low in reached}
                - reached
            ):
                reached |= more
            if upper not in reached:
                faults.append(f"{net} {lower}-{upper} at {x} {y}")
    return faults


def test_the_wires_of_a_supply_meet_wherever_they_cross(layout: Layout) -> None:
    """Join the rails to the first layer of straps, and each layer of straps to the next."""
    rules = _rules(layout.pdk)
    routed = (layout.folder / "bank_final.def").read_text(encoding="utf-8")
    layers = [rules.rail_layer, *(strap.layer for strap in rules.straps)]
    assert len(layers) == 3
    assert [
        fault
        for net in ("VDD", "VSS")
        for fault in _crossings_without_a_way_up(routed, net, layers)
    ] == []


def test_every_port_has_a_buffer_of_its_own(layout: Layout) -> None:
    """Load the source of an input with one buffer, and drive an output from nothing else."""
    netlist = (layout.folder / "bank_final.v").read_text(encoding="utf-8")
    cells = _cells(netlist).values()
    ports = ["load", "rst_n", *(f"{bus}[{bit}]" for bus in "aq" for bit in range(8))]
    for port in ports:
        reached = [kind for kind, pins in cells if port in map(str.strip, pins.values())]
        assert len(reached) == 1, (port, reached)
        assert reached[0].startswith(f"{layout.pdk.cell_prefix}buf_"), (port, reached)


def test_constant_outputs_come_from_a_cell(layout: Layout) -> None:
    """Drive the two outputs that never change with the tie cells of the process."""
    folder, rules = layout.folder, _rules(layout.pdk)
    netlist = (folder / "bank_final.v").read_text(encoding="utf-8")
    kinds = [kind for kind, _ in _cells(netlist).values()]
    ties = {rules.tie_high.split("/")[0], rules.tie_low.split("/")[0]}
    assert "'b" not in netlist
    assert sum(kind in ties for kind in kinds) == 2


def test_the_estimate_of_the_wires_is_near_their_extraction(layout: Layout) -> None:
    """Compare the capacitance that placement expects with the one that routing made.

    The step repairs loads and slopes by the estimate, so a value that is far too small hides
    what the check after routing finds.
    """
    top, folder = layout.case.design.top_module, layout.folder
    lines = (folder / "pnr.tcl").read_text(encoding="utf-8").splitlines()
    first = lines.index("set_cmd_units -resistance ohm -capacitance fF")
    properties = [line for line in lines[first:] if line.startswith(("set_cmd", "set_layer_rc"))]
    signal = next(line for line in lines if line.startswith("set_wire_rc -signal"))
    script = [
        "set PDK_ROOT $::env(PDK_ROOT)",
        next(line for line in lines if line.startswith("read_liberty")),
        f"read_db {top}_final.odb",
        *properties,
        signal,
        f"estimate_parasitics -placement -spef_file {top}_estimate.spef",
    ]
    (folder / "estimate.tcl").write_text("\n".join(script) + "\n", encoding="utf-8")
    subprocess.run(
        ["openroad", "-exit", "estimate.tcl"],
        cwd=folder,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        check=True,
        timeout=time_limit(300),
    )

    estimated = _capacitance_of_the_wires(folder / f"{top}_estimate.spef")
    extracted = _capacitance_of_the_wires(folder / f"{top}_final.spef")

    assert 0.8 < estimated / extracted < 1.25


def test_the_neuron_keeps_every_limit_before_its_wires_are_routed(tmp_path: Path) -> None:
    """Take the neuron, whose clock reaches 49 registers, to its global routing.

    A clock tree of uneven halves gives one of its buffers more loads than the limit allows.
    The small design of the other tests has too few registers to show it.
    """
    process_files(PDKType.SKY130)
    case = CASES["sky130"]
    source = REPOSITORY / case.source
    (tmp_path / source.name).write_bytes(source.read_bytes())
    for name, text in scripts(case).items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    placed, routed, _ = (
        (tmp_path / "pnr.tcl").read_text(encoding="utf-8").partition("\nrepair_antennas ")
    )
    assert routed
    judged = [
        "estimate_parasitics -global_routing",
        "report_check_types -max_slew -max_capacitance -max_fanout -violators",
        "puts judged",
    ]
    (tmp_path / "pnr.tcl").write_text("\n".join([placed, *judged, ""]), encoding="utf-8")

    ended = _make(tmp_path, "pnr")

    assert ended.returncode == 0, ended.stdout[-2000:]
    assert ended.stdout.rstrip().endswith("judged")
    assert "VIOLATED" not in ended.stdout


def test_an_inverter_of_the_clock_stands_behind_the_tree(tmp_path: Path) -> None:
    """Give each register a copy of its own, so that one tree from the port reaches them all.

    The synthesis step makes such copies itself. A netlist of another tool, as this one, can
    hold a single inverter for several registers.
    """
    _bundle(tmp_path, process_files(PDKType.SKY130))
    registers = "".join(
        f"  sky130_fd_sc_hd__dfxtp_1 r{bit} (.CLK(turned), .D(a[{bit}]), .Q(q[{bit}]));\n"
        for bit in range(8)
    )
    netlist = f"""\
module bank (clk, a, q);
  input clk;
  input [7:0] a;
  output [7:0] q;
  wire turned;
  sky130_fd_sc_hd__clkinv_2 turn (.A(clk), .Y(turned));
{registers}endmodule
"""
    (tmp_path / "synth_bank.v").write_text(netlist, encoding="utf-8")
    script = tmp_path / "pnr.tcl"
    placed, routed, _ = script.read_text(encoding="utf-8").partition("\n# Routing\n")
    assert routed
    script.write_text(f"{placed}\nwrite_verilog bank_placed.v\n", encoding="utf-8")

    ended = _make(tmp_path, "pnr", "synth")

    assert ended.returncode == 0, ended.stdout[-2000:]
    cells = _cells((tmp_path / "bank_placed.v").read_text(encoding="utf-8")).values()
    clocks = [pins["CLK"] for kind, pins in cells if "__dfxtp_" in kind]
    sources = {pins["Y"]: pins["A"] for kind, pins in cells if "__clkinv_" in kind}
    assert len(clocks) == len(set(clocks)) == 8
    assert set(clocks) == set(sources)
    assert all(source.startswith("clknet_") for source in sources.values())


@pytest.mark.parametrize(
    ("megahertz", "reserve_ns", "side"),
    [pytest.param(500.0, 0.25, "max", id="setup"), pytest.param(50.0, 0.8, "min", id="hold")],
)
def test_the_timing_that_placement_misses_is_repaired(
    tmp_path: Path, megahertz: float, reserve_ns: float, side: str
) -> None:
    """Meet a fast clock, and a long reserve for hold, on cells that lie where they may.

    The placed cells alone miss each of them by more than a quarter of a nanosecond.
    """
    asked = replace(bank_design(), target_frequency_mhz=megahertz, hold_uncertainty_ns=reserve_ns)
    _bundle(tmp_path, process_files(PDKType.SKY130), asked)
    script = tmp_path / "pnr.tcl"
    placed, routed, _ = script.read_text(encoding="utf-8").partition("\n# Routing\n")
    assert routed
    placed, clocked, repaired = placed.rpartition("\nestimate_parasitics -placement\n")
    judged = f"report_worst_slack -{side}\n"
    script.write_text(f"{placed}{clocked}{judged}{repaired}\n{judged}", encoding="utf-8")

    ended = _make(tmp_path, "pnr")

    assert ended.returncode == 0, ended.stdout[-2000:]
    slacks = re.findall(rf"^worst slack {side} (\S+)$", ended.stdout, re.MULTILINE)
    before, after = map(float, slacks)
    assert before < -0.25
    assert after >= 0.0


def test_the_layout_step_needs_the_extraction_rules(tmp_path: Path) -> None:
    """End before any work without these rules, and leave no result of an earlier run."""
    pdk = process_files(PDKType.SKY130)
    rules = replace(_rules(pdk), extraction_rules=("absent.rules",))
    _bundle(tmp_path, replace(pdk, physical_rules=rules))
    results = [tmp_path / f"bank_final.{kind}" for kind in ("odb", "def", "v", "spef")]
    for result in results:
        result.write_text("an earlier run", encoding="utf-8")

    ended = _make(tmp_path, "pnr", "floorplan")

    assert ended.returncode != 0
    assert "no installed rules for the extraction of wires" in ended.stdout
    assert not any(result.exists() for result in results)


def test_a_core_that_is_too_small_is_an_error(tmp_path: Path) -> None:
    """Write no result when the cells need more area than the core has."""
    _bundle(tmp_path, process_files(PDKType.SKY130), bank_design(52.0))
    assert _make(tmp_path, "floorplan").returncode == 0

    ended = _make(tmp_path, "pnr", "floorplan")

    assert ended.returncode != 0
    assert re.search(r"GPL-0301\] Utilization 1\d\d\.\d+ % exceeds 100%", ended.stdout)
    assert not (tmp_path / "bank_final.def").exists()


def test_cells_without_supply_are_an_error(tmp_path: Path) -> None:
    """End the floorplan when the rules name no pin that reaches the ground rail."""
    pdk = process_files(PDKType.SKY130)
    rules = replace(_rules(pdk), ground_pins=("VNB",))
    _bundle(tmp_path, replace(pdk, physical_rules=rules))

    ended = _make(tmp_path, "floorplan")

    assert ended.returncode != 0
    assert re.search(
        r"error: \d+ supply pins belong to no net, such as \S+/VGND$", ended.stdout, re.M
    )
    assert not (tmp_path / "bank_floorplan.odb").exists()


@pytest.mark.parametrize("net", ["VDD", "VSS"])
def test_a_floorplan_with_loose_rails_is_an_error(tmp_path: Path, net: str) -> None:
    """End before the database is written when the rails of one net miss their straps."""
    _bundle(tmp_path, process_files(PDKType.SKY130))
    script = tmp_path / "floorplan.tcl"
    built, checked = script.read_text(encoding="utf-8").split("\npdngen\n")
    loosen = f"""\
foreach wire [[[ord::get_db_block] findNet {net}] getSWires] {{
    foreach shape [$wire getWires] {{
        if {{[$shape isVia]}} {{ odb::dbSBox_destroy $shape }}
    }}
}}"""
    script.write_text(f"{built}\npdngen\n{loosen}\n{checked}", encoding="utf-8")

    ended = _make(tmp_path, "floorplan")

    assert ended.returncode != 0
    assert re.search(rf"ERROR PSM-\d+\] Check connectivity failed on {net}\.", ended.stdout)
    assert not (tmp_path / "bank_floorplan.odb").exists()


def test_a_process_may_do_without_taps_and_grid(tmp_path: Path) -> None:
    """Lay out a core whose cells tie their wells themselves and whose design has one net."""
    pdk = process_files(PDKType.SKY130)
    rules = replace(_rules(pdk), end_cap="", well_tap="")
    design = _bundle(tmp_path, replace(pdk, physical_rules=rules))
    script = FloorplanGenerator.generate(
        replace(pdk, physical_rules=rules), replace(design, power_nets=["VDD"])
    )
    (tmp_path / "floorplan.tcl").write_text(script, encoding="utf-8")

    ended = _make(tmp_path, "floorplan")

    assert ended.returncode == 0, ended.stdout[-2000:]
    assert (tmp_path / "bank_floorplan.odb").exists()
