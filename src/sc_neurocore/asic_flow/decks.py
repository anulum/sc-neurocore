# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Yosys, OpenROAD, SDC, and GDSII deck generation

"""Generate synthesis, physical-design, timing, and stream-out decks."""

from __future__ import annotations

import math
import textwrap
from typing import Sequence

from sc_neurocore.asic_flow.design import DesignParams
from sc_neurocore.asic_flow.pdk import PDKConfig
from sc_neurocore.asic_flow.physical import PhysicalRules


class SynthesisGenerator:
    """Generates the Tcl script that synthesises a design with Yosys."""

    @staticmethod
    def generate(pdk: PDKConfig, design: DesignParams) -> str:
        """Render the synthesis script for ``design`` and ``pdk``.

        Run it with ``yosys -c``. The passes of ``design.sc_optimisation`` work on whole
        words, before the design is mapped to gates. The modules are joined, except the seed
        generators when their hierarchy is preserved.

        The script ends with an error when a cell stays without a counterpart in the
        library, and when a register has a start value but no reset: a cell of the process
        starts with an unknown value.

        Parameters
        ----------
        pdk : PDKConfig
            Process whose Liberty file holds the cells. A path that begins with
            ``$PDK_ROOT`` is completed from the environment in which the script runs. The
            mapping does not use its excluded cells, which needs Yosys 0.39 or newer.
        design : DesignParams
            RTL files, top module, clock and optimisation settings. Files that end in
            ``.sv`` are read as SystemVerilog.

        Returns
        -------
        str
            The Tcl script. It writes ``synth_<top>.v`` and ``synth_<top>.json``.
        """
        pdk.check_texts()
        design.check_texts()
        top = design.top_module
        rtl_reads = "\n".join(
            f"read_verilog {'-sv ' if file.endswith('.sv') else ''}{file}"
            for file in design.rtl_files or [f"{top}.v"]
        )
        keep_seeds = ""
        if design.sc_optimisation.preserve_lfsr_hierarchy:
            keep_seeds = (
                "# Keep the seed generators as modules, to follow them in the netlist\n"
                "setattr -mod -set keep_hierarchy 1 *lfsr*\n"
            )
        excluded = "".join(f" -dont_use {name}" for name in pdk.excluded_cells)
        sc_passes = "\n".join(design.sc_optimisation.yosys_passes())
        abc_delay_ps = design.clock_period_ns * 1000.0 * design.sc_optimisation.abc_delay_margin

        return f"""\
# SC-NeuroCore ASIC synthesis, run with: yosys -c
# PDK: {pdk.pdk_type.value}
# Target: {top} @ {design.target_frequency_mhz} MHz
yosys -import
{pdk.tcl_prologue}
# Read the RTL and join its modules
{rtl_reads}
hierarchy -check -top {top}
{keep_seeds}procs
flatten
opt_expr
opt_clean
opt -nodffe -nosdff
fsm
opt

# Stochastic-computing optimisation, while adders and counters are still whole words
{sc_passes}
peepopt
opt_clean
alumacc
opt
memory -nomap
opt_clean

# Yosys 0.70 reads what ABC prints at its prompt. Without a known terminal the prompt wraps a
# call after 80 characters, the call names a temporary folder, and Yosys waits without an end.
set ::env(COLUMNS) 4096

# Map to gates. A cell starts with an unknown value, so refuse a register without a reset
# that relies on a start value.
synth -run fine:check
select -set registers_without_reset a:init %ci1 {{t:$_DFF_?_}} {{t:$_DFFE_??_}} %u %i
select -assert-none @registers_without_reset %co1 a:init %i

# Map to the cells of the process
read_liberty -lib {pdk.liberty_file}
dfflibmap -liberty {pdk.liberty_file}{excluded}
abc -liberty {pdk.liberty_file} -D {abc_delay_ps:.0f}{excluded}
opt_clean -purge
check -mapped -assert

write_verilog -noattr synth_{top}.v
write_json synth_{top}.json
# The readers of OpenSTA and OpenROAD refuse the word "signed". Every connection of a mapped
# netlist has its full width, so the word means nothing there.
set netlist [open synth_{top}.v r]
set text [read $netlist]
close $netlist
regsub -all -line {{^(\\s*(?:input|output|inout|wire)) signed}} $text {{\\1}} text
set netlist [open synth_{top}.v w]
puts -nonewline $netlist $text
close $netlist

stat -liberty {pdk.liberty_file}
"""


def _refusal(reason: str) -> str:
    return f"puts stderr {{error: {reason}}}\nexit 1\n"


def _layout_refusal(pdk: PDKConfig) -> str:
    return _refusal(
        f"the process {pdk.pdk_type.value} has no layout rules;"
        " state them in PDKConfig.physical_rules"
    )


_LOOSE_SUPPLY_PINS = """\
# The check of the grid sees only pins that belong to a net
set loose {}
foreach cell [[ord::get_db_block] getInsts] {
    foreach pin [$cell getITerms] {
        if {[$pin getSigType] in {POWER GROUND} && [$pin getNet] eq "NULL"} {
            lappend loose [$cell getName]/[[$pin getMTerm] getName]
        }
    }
}
if {[llength $loose]} {
    puts stderr "error: [llength $loose] supply pins belong to no net, such as [lindex $loose 0]"
    exit 1
}
"""


class FloorplanGenerator:
    """Generates OpenROAD floorplan TCL scripts."""

    @staticmethod
    def generate(pdk: PDKConfig, design: DesignParams) -> str:
        """Render the script that lays out the core, its power grid and the ports.

        The script reads the synthesised netlist and writes the database
        ``<top>_floorplan.odb``. It ends with an error when a cell is not connected to the
        power grid.

        Parameters
        ----------
        pdk : PDKConfig
            Process with its files and its ``physical_rules``. Without these rules the
            script only says so and ends with an error.
        design : DesignParams
            Areas and power nets. The first net is the supply and the second the ground of
            every cell. With fewer than two power nets the script builds no power grid. With
            more it only says that it cannot supply them, and ends with an error.

        Returns
        -------
        str
            Script for ``openroad -exit``.

        Raises
        ------
        ValueError
            The core misses the shape or the room to the die that the design asks for.
        """
        pdk.check_texts()
        design.check_texts()
        design.check_floor_plan()
        rules = pdk.physical_rules
        if rules is None:
            return _layout_refusal(pdk)
        if len(design.power_nets) > 2:
            return _refusal(
                "the power grid joins one supply and one ground;"
                f" the design names {', '.join(design.power_nets)}"
            )
        die = " ".join(f"{edge:g}" for edge in design.die_area_um)
        core = " ".join(f"{edge:g}" for edge in design.core_area_um)
        # Each command adds tracks, so those of the LEF stay out when the process states its own
        tracks = "\n".join(
            f"make_tracks {track.layer}"
            f" -x_offset {track.offset_um:g} -x_pitch {track.pitch_um:g}"
            f" -y_offset {track.offset_um:g} -y_pitch {track.pitch_um:g}"
            for track in rules.tracks
        )
        row_cells = ""
        if rules.end_cap:
            row_cells += f" -endcap_master {rules.end_cap}"
        if rules.well_tap:
            row_cells += (
                f" -tapcell_master {rules.well_tap} -distance {rules.well_tap_distance_um:g}"
            )
        return f"""\
# SC-NeuroCore ASIC Floorplan — OpenROAD
{pdk.tcl_prologue}
read_liberty {pdk.liberty_file}
read_lef {pdk.tech_lef}
read_lef {pdk.lef_file}
read_verilog synth_{design.top_module}.v
link_design {design.top_module}
read_sdc constraints.sdc

initialize_floorplan -site {rules.site} \\
    -die_area {{{die}}} \\
    -core_area {{{core}}}
{tracks or "make_tracks"}

# Constant inputs get their value from a cell
insert_tiecells {rules.tie_high}
insert_tiecells {rules.tie_low}
{f"tapcell{row_cells}" if row_cells else ""}
{FloorplanGenerator._power_grid(rules, design.power_nets)}
# Ports with a stated place first
if {{[file exists pins.tcl]}} {{ source pins.tcl }}
place_pins -hor_layers {rules.pin_layers[0]} -ver_layers {rules.pin_layers[1]}
write_db {design.top_module}_floorplan.odb
"""

    @staticmethod
    def _power_grid(rules: PhysicalRules, nets: Sequence[str]) -> str:
        if len(nets) < 2:
            return ""
        power, ground = nets
        lines = []
        for net, pins, kind in (
            (power, rules.power_pins, "-power"),
            (ground, rules.ground_pins, "-ground"),
        ):
            lines += [
                f"add_global_connection -net {net} -pin_pattern {{^{pin}$}} {kind}" for pin in pins
            ]
        layers = [rules.rail_layer, *(strap.layer for strap in rules.straps)]
        lines += [
            "global_connect",
            f"set_voltage_domain -name CORE -power {power} -ground {ground}",
            f"define_pdn_grid -name core -voltage_domains CORE -pins {{{' '.join(layers[1:])}}}",
            f"add_pdn_stripe -grid core -layer {rules.rail_layer} -width {rules.rail_width_um:g}"
            " -followpins",
        ]
        lines += [
            f"add_pdn_stripe -grid core -layer {strap.layer} -width {strap.width_um:g}"
            f" -spacing {strap.spacing_um:g} -offset {strap.offset_um:g} -pitch {strap.pitch_um:g}"
            for strap in rules.straps
        ]
        lines += [
            f"add_pdn_connect -grid core -layers {{{lower} {upper}}}"
            for lower, upper in zip(layers, layers[1:])
        ]
        lines += ["pdngen", f"check_power_grid -net {power}", f"check_power_grid -net {ground}"]
        return "\n".join(["# Power grid", *lines, _LOOSE_SUPPLY_PINS])


class PlaceRouteGenerator:
    """Generates OpenROAD place-and-route TCL scripts."""

    @staticmethod
    def generate(pdk: PDKConfig, design: DesignParams) -> str:
        """Render the script that places and routes the design and extracts its wires.

        The script reads ``<top>_floorplan.odb`` and writes ``<top>_final`` as database,
        DEF, Verilog and SPEF, and for a process with a comparison deck also as a netlist of
        cells with their supplies (CDL). It first removes such files of an earlier run, and it
        writes them only when the router left no design rule and no antenna rule broken.

        Parameters
        ----------
        pdk : PDKConfig
            Process with its files and its ``physical_rules``. Without these rules the
            script only says so and ends with an error.
        design : DesignParams
            Name of the design and share of the core that its cells may fill.

        Returns
        -------
        str
            Script for ``openroad -exit``.
        """
        pdk.check_texts()
        design.check_texts()
        rules = pdk.physical_rules
        if rules is None:
            return _layout_refusal(pdk)
        top = design.top_module
        diode = rules.antenna_diode
        excluded = ""
        if pdk.excluded_cells:
            excluded = f"set_dont_use {{{' '.join(pdk.excluded_cells)}}}\n"
        extraction = " ".join(f'"{path}"' for path in rules.extraction_rules)
        wires = "".join(
            f"set_layer_rc -layer {wire.layer} -resistance {wire.resistance_ohm_per_um}"
            f" -capacitance {wire.capacitance_ff_per_um}\n"
            for wire in rules.wires
        )
        if wires:
            wires = f"set_cmd_units -resistance ohm -capacitance fF\n{wires}"
        circuit = ""
        if rules.comparison_deck:
            cells = rules.comparison_deck.cell_circuits
            circuit = f'write_cdl -include_fillers -masters "{cells}" {top}_final.cdl\n'
        return f"""\
# SC-NeuroCore ASIC Place & Route — OpenROAD
# Target: {top}
{pdk.tcl_prologue}
foreach suffix {{odb def v cdl spef}} {{ file delete {top}_final.$suffix }}
set extraction_rules ""
foreach rules [list {extraction}] {{
    if {{$extraction_rules eq "" && [file exists $rules]}} {{ set extraction_rules $rules }}
}}
if {{$extraction_rules eq ""}} {{
    puts stderr "error: the process has no installed rules for the extraction of wires"
    exit 1
}}

read_liberty {pdk.liberty_file}
read_db {top}_floorplan.odb
read_sdc constraints.sdc
{excluded}# Resistance and capacitance of the wires until they exist
{wires}set_wire_rc -signal -layer {rules.wire_estimate_layers[0]}
set_wire_rc -clock -layer {rules.wire_estimate_layers[1]}
set_routing_layers -signal {"-".join(rules.signal_layers)} -clock {"-".join(rules.clock_layers)}
# Leave a part of each layer free for the detailed router
set_global_routing_layer_adjustment {"-".join(rules.signal_layers)} 0.3

# Placement
buffer_ports -buffer_cell {pdk.cell_prefix}buf_2
global_placement -density {design.utilisation:.2f}
estimate_parasitics -placement
# A routed wire can be longer than its estimate
repair_design -slew_margin 20 -cap_margin 20
detailed_placement

# Clock tree
repair_clock_inverters
# Halves of equal size keep every branch within the limit for the fanout
clock_tree_synthesis -sink_clustering_enable -clustering_unbalance_ratio 0.5 \\
    -repair_clock_nets \\
    -root_buf {rules.clock_root_buffer} \\
    -buf_list {{{" ".join(rules.clock_buffers)}}}
set_propagated_clock [all_clocks]
detailed_placement
estimate_parasitics -placement
repair_timing -setup
repair_timing -hold
detailed_placement
check_placement

# Routing
global_route -guide_file route_{top}.guide -congestion_iterations 30
repair_antennas {diode}
detailed_route -output_drc route_drc_{top}.rpt -output_maze route_maze_{top}.log
for {{set attempt 0}} {{$attempt < 5 && [check_antennas]}} {{incr attempt}} {{
    repair_antennas {diode}
    detailed_route -output_drc route_drc_{top}.rpt -output_maze route_maze_{top}.log
}}
# The router ends without an error although rules stay broken
set report [open route_drc_{top}.rpt]
set broken [regexp -all -line {{^\\s*violation type}} [read $report]]
close $report
set antennas [check_antennas]
if {{$broken || $antennas}} {{
    puts stderr "error: the routing breaks $broken design rules and $antennas antenna rules"
    exit 1
}}

filler_placement {{{" ".join(rules.fill_cells)}}}
global_connect
check_placement

# The netlist holds only cells that carry a signal
set mechanical {{}}
foreach library [[ord::get_db] getLibs] {{
    foreach master [$library getMasters] {{
        set signals 0
        foreach pin [$master getMTerms] {{
            if {{[$pin getSigType] ni {{POWER GROUND}}}} {{ incr signals }}
        }}
        if {{$signals == 0}} {{ lappend mechanical [$master getName] }}
    }}
}}
write_db {top}_final.odb
write_def {top}_final.def
write_verilog -remove_cells $mechanical {top}_final.v
{circuit}set_extraction_rules_file $extraction_rules
extract_parasitics
write_spef {top}_final.spef
"""


class SDCGenerator:
    """Generates Synopsys Design Constraints (SDC) for STA."""

    @staticmethod
    def generate(pdk: PDKConfig, design: DesignParams) -> str:
        """Render the constraints on clock, inputs, outputs, reset, slopes and loads.

        The reset is timed like every other input, so its release is checked at each
        register (recovery and removal) and wherever the reset serves as data. A stated
        window applies to the edge that releases it, rising for an active-low reset. Nothing is
        cut: a path that a constraint cuts is missing from every later report. The timing
        cannot judge a reset that is released without regard to the clock; such a reset
        needs a synchroniser in front of the design.

        Parameters
        ----------
        pdk : PDKConfig
            Process whose buffer drives the inputs.
        design : DesignParams
            Clock, reset and the window in which the reset is released.

        Returns
        -------
        str
            Constraints in nanoseconds and picofarads.

        Raises
        ------
        ValueError
            The reset is released at its latest before its earliest time, or at a time that
            is not finite.
        """
        pdk.check_texts()
        design.check_texts()
        period = design.clock_period_ns
        release = ""
        if design.reset_release_ns is not None:
            earliest, latest = design.reset_release_ns
            if not (math.isfinite(earliest) and math.isfinite(latest) and earliest <= latest):
                raise ValueError(
                    f"reset_release_ns must be two ascending finite times, got {earliest}, {latest}"
                )
            # Only the edge that ends the reset; its start keeps the budget of an input
            edge = "rise" if design.reset_active_low else "fall"
            reset = f"-{edge} -clock {design.clock_name} [get_ports {design.reset_name}]"
            release = (
                f"# The reset {design.reset_name} is released in this window\n"
                f"set_input_delay -min {earliest:.3f} {reset}\n"
                f"set_input_delay -max {latest:.3f} {reset}\n"
            )
        return textwrap.dedent(f"""\
# SC-NeuroCore ASIC Constraints — SDC
# Clock: {design.clock_name} @ {design.target_frequency_mhz} MHz

create_clock [get_ports {design.clock_name}] \\
    -name {design.clock_name} \\
    -period {period:.3f}

# Clock uncertainty: 10% of the period for setup; for hold, which the period does not change,
# a fixed time
set_clock_uncertainty -setup {period * 0.1:.3f} [get_clocks {design.clock_name}]
set_clock_uncertainty -hold {design.hold_uncertainty_ns:.3f} [get_clocks {design.clock_name}]

# Input/output delays (25% of period). The reset is an input too: its release is timed.
set_input_delay {period * 0.25:.3f} -clock {design.clock_name} [delete_from_list [all_inputs] [get_ports {design.clock_name}]]
set_output_delay {period * 0.25:.3f} -clock {design.clock_name} [all_outputs]
{release}
# Max transition / fanout
set_max_transition {period * 0.15:.3f} [current_design]
set_max_fanout {design.sc_optimisation.max_fanout} [current_design]

# Driving cell
set_driving_cell -lib_cell {pdk.cell_prefix}buf_2 [delete_from_list [all_inputs] [get_ports {design.clock_name}]]

# Load
set_load 0.05 [all_outputs]
""")


_WRITE_MASKS = """\
import os
import sys

import pya


def refuse(reason):
    # KLayout ends with 0 when SystemExit carries a text, so it gets a number.
    print("error: " + reason, file=sys.stderr)
    sys.exit(1)


def installed(path):
    found = os.path.abspath(path.replace("$PDK_ROOT", os.environ.get("PDK_ROOT", "$PDK_ROOT")))
    if not os.path.isfile(found):
        refuse("there is no file " + found)
    return found


def routed(unit, layer_map=""):
    # The cells stay empty here: their drawing in the LEF is only an outline.
    options = pya.LoadLayoutOptions()
    reader = options.lefdef_config
    reader.lef_files = LEF_FILES
    reader.read_lef_with_def = False
    reader.macro_resolution_mode = 2
    reader.dbu = unit
    reader.map_file = layer_map
    # Without a layer map each purpose gets a layer of its own, named after both.
    reader.routing_suffix, reader.routing_datatype = "/NET", 0
    reader.special_routing_suffix, reader.special_routing_datatype = "/SPNET", 1
    reader.via_geometry_suffix, reader.via_geometry_datatype = "/VIA", 2
    reader.pins_suffix, reader.pins_datatype = "/PIN", 3
    reader.labels_suffix, reader.labels_datatype = "/LABEL", 4
    layout = pya.Layout()
    layout.read(DESIGN, options)
    return layout


def mapped(path):
    # A line holds "layer PURPOSE,... number number" or "NAME layer/PURPOSE,... number number".
    # A purpose such as VIA:SIZE:0.1X0.1 covers some shapes only and keeps its full name here.
    known = set()
    with open(path, encoding="utf-8") as lines:
        for line in lines:
            fields = line.partition("#")[0].split()
            if len(fields) == 4:
                for entry in fields[1].split(","):
                    known.add(entry if fields[0] == "NAME" else fields[0] + "/" + entry)
    return known


if os.path.exists(MASKS):
    os.remove(MASKS)
DESIGN, LAYER_MAP, CELL_MASKS = installed(DESIGN), installed(LAYER_MAP), installed(CELL_MASKS)
LEF_FILES = [installed(path) for path in LEF_FILES]

cells = pya.Layout()
cells.read(CELL_MASKS)
drawn = {info.name for info in routed(cells.dbu).layer_infos() if "/" in info.name}
known = mapped(LAYER_MAP)
lost = sorted(name for name in drawn - known if name.partition("/")[0] + "/ALL" not in known)
if lost:
    refuse("the layer map has no entry for " + ", ".join(lost))

masks = routed(cells.dbu, LAYER_MAP)
kinds = [cell for cell in masks.each_cell() if cell.is_ghost_cell()]
drawings = {cell.name: cells.cell(cell.name) for cell in kinds}
unknown = sorted(name for name, cell in drawings.items() if cell is None or cell.bbox().empty())
if unknown:
    refuse("the cell masks hold no drawing of " + ", ".join(unknown))
for cell in kinds:
    cell.copy_tree(drawings[cell.name])
tops = [cell.name for cell in masks.top_cells()]
if tops != [TOP]:
    refuse("the masks hold " + ", ".join(tops) + " instead of " + TOP + " alone")

for (layer, purpose), below in CLOSED_GAPS:
    number = masks.layer(layer, purpose)
    shapes = pya.Region(masks.top_cell().begin_shapes_rec(number)).merged()
    # Two shapes that grow by this much touch across every even gap below the limit, but not
    # across the limit itself. An odd one is off the grid, which the rules refuse anyway.
    reach = (round(below / masks.dbu) - 1) // 2
    pieces = (shapes.sized(reach, reach, 2).sized(-reach, -reach, 2) - shapes).merged()
    masks.top_cell().shapes(number).insert(pieces)
    print("%d gaps below %g um closed on layer %d/%d" % (pieces.count(), below, layer, purpose))

options = pya.SaveLayoutOptions()
options.format = "GDS2"
options.gds2_write_timestamps = False
masks.write(MASKS + ".partial", options)
os.replace(MASKS + ".partial", MASKS)
print("%s: %d kinds of cells, database unit %g um" % (MASKS, len(kinds), masks.dbu))
"""


class GDSIIExporter:
    """Generate the script that writes the masks of the routed design."""

    @staticmethod
    def generate(pdk: PDKConfig, design: DesignParams) -> str:
        """Render the shell script that writes ``<top>.gds`` with KLayout.

        The script reads the routed design ``<top>_final.def``, gives each wire, via and port
        its numbers from the layer map of the process and puts the drawing of every cell in
        its place. It closes the gaps that :attr:`PhysicalRules.closed_gaps` names, with
        pieces of its own; no cell is changed. The same input gives the same file, byte for
        byte.

        Parameters
        ----------
        pdk : PDKConfig
            Process with its LEF files and layout rules. ``$PDK_ROOT`` in a path is taken from
            the environment when the script runs.
        design : DesignParams
            Design whose top module is written.

        Returns
        -------
        str
            The script, to be run with ``bash``. It ends with an error, and leaves no file
            ``<top>.gds``, when an input file is absent, a layer of the design has no number
            or a cell has no drawing. For a process that states neither
            :attr:`PhysicalRules.cell_masks` nor a layer map it only says so and fails.
        """
        pdk.check_texts()
        design.check_texts()
        rules = pdk.physical_rules
        top = design.top_module
        header = f"#!/usr/bin/env bash\n# SC-NeuroCore masks of {top} — KLayout\n"
        if rules is None or not (rules.cell_masks and rules.layer_map):
            return (
                f"{header}echo 'error: the process {pdk.pdk_type.value} states no cell masks and"
                " layer map; write the masks with the tools of its vendor' >&2\nexit 1\n"
            )
        values = {
            "TOP": top,
            "DESIGN": f"{top}_final.def",
            "MASKS": f"{top}.gds",
            "LEF_FILES": [pdk.tech_lef, pdk.lef_file],
            "LAYER_MAP": rules.layer_map,
            "CELL_MASKS": rules.cell_masks,
            "CLOSED_GAPS": [(gap.layer, gap.below_um) for gap in rules.closed_gaps],
        }
        settings = "".join(f"{name} = {value!r}\n" for name, value in values.items())
        return f"""\
{header}set -euo pipefail
folder=$(mktemp -d)
trap 'rm -rf "$folder"' EXIT
cat > "$folder/masks.py" <<'PYTHON'
{settings}
{_WRITE_MASKS}PYTHON
klayout -b -r "$folder/masks.py"
"""
