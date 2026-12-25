# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Yosys, OpenROAD, SDC, and GDSII deck generation

"""Generate synthesis, physical-design, timing, and stream-out decks."""

from __future__ import annotations

import math
import textwrap

from sc_neurocore.asic_flow.design import DesignParams
from sc_neurocore.asic_flow.pdk import PDKConfig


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


class FloorplanGenerator:
    """Generates OpenROAD floorplan TCL scripts."""

    @staticmethod
    def generate(pdk: PDKConfig, design: DesignParams) -> str:
        """Render the OpenROAD floorplan and optional two-net power grid."""
        die = design.die_area_um
        core = design.core_area_um
        power = design.power_nets

        power_ring = ""
        if len(power) >= 2:
            power_ring = textwrap.dedent(f"""\
# Power grid
add_global_connection -net {power[0]} -pin_pattern "VPWR|VDD|vdd" -power
add_global_connection -net {power[1]} -pin_pattern "VGND|VSS|vss" -ground

set_voltage_domain -name CORE -power {power[0]} -ground {power[1]}

define_pdn_grid -name core_grid -pins {{{power[0]} {power[1]}}} \\
    -voltage_domains CORE

add_pdn_stripe -grid core_grid -layer met1 -width 0.48 -pitch 5.44 \\
    -offset 0 -followpins
add_pdn_stripe -grid core_grid -layer met4 -width 1.6 -pitch 27.14 \\
    -offset 13.57
add_pdn_stripe -grid core_grid -layer met5 -width 1.6 -pitch 27.2 \\
    -offset 13.6

add_pdn_connect -grid core_grid -layers {{met1 met4}}
add_pdn_connect -grid core_grid -layers {{met4 met5}}
""")

        return textwrap.dedent(f"""\
# SC-NeuroCore ASIC Floorplan — OpenROAD
# Die: {die[2] - die[0]}×{die[3] - die[1]} µm

# Read technology
read_lef {pdk.tech_lef}
read_lef {pdk.lef_file}

# Read synthesized netlist
read_verilog synth_{design.top_module}.v
link_design {design.top_module}

# Read timing constraints
read_sdc constraints.sdc

# Initialize floorplan
initialize_floorplan \\
    -die_area {{{die[0]} {die[1]} {die[2]} {die[3]}}} \\
    -core_area {{{core[0]} {core[1]} {core[2]} {core[3]}}} \\
    -site unithd

# IO placement
place_pins -hor_layers met3 -ver_layers met2

{power_ring}
""")


class PlaceRouteGenerator:
    """Generates OpenROAD place-and-route TCL scripts."""

    @staticmethod
    def generate(pdk: PDKConfig, design: DesignParams) -> str:
        """Render the OpenROAD placement, clock-tree, and routing script."""
        return textwrap.dedent(f"""\
# SC-NeuroCore ASIC Place & Route — OpenROAD
# Target: {design.top_module}

# Global placement
global_placement -density {design.utilisation:.2f} -pad_left 2 -pad_right 2

# Clock tree synthesis
clock_tree_synthesis -root_buf {pdk.cell_prefix}buf_2 \\
    -buf_list {{{pdk.cell_prefix}buf_4 {pdk.cell_prefix}buf_8}} \\
    -wire_unit 10

# Repair hold violations
estimate_parasitics -placement
repair_timing -hold

# Detailed placement
detailed_placement

# Check placement
check_placement

# Filler cell insertion
filler_placement {pdk.cell_prefix}fill_1 {pdk.cell_prefix}fill_2

# Global routing
global_route -guide_file route_{design.top_module}.guide \\
    -congestion_iterations 30

# Detailed routing
detailed_route -output_drc route_drc_{design.top_module}.rpt \\
    -output_maze route_maze_{design.top_module}.log

# Write outputs
write_def {design.top_module}_final.def
write_verilog {design.top_module}_final.v
""")


class SDCGenerator:
    """Generates Synopsys Design Constraints (SDC) for STA."""

    @staticmethod
    def generate(pdk: PDKConfig, design: DesignParams) -> str:
        """Render the constraints on clock, inputs, outputs, reset, slopes and loads.

        The reset is timed like every other input, so its release is checked at each
        register (recovery and removal) and wherever the reset serves as data. Nothing is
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
        period = design.clock_period_ns
        release = ""
        if design.reset_release_ns is not None:
            earliest, latest = design.reset_release_ns
            if not (math.isfinite(earliest) and math.isfinite(latest) and earliest <= latest):
                raise ValueError(
                    f"reset_release_ns must be two ascending finite times, got {earliest}, {latest}"
                )
            reset = f"-clock {design.clock_name} [get_ports {design.reset_name}]"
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

# Clock uncertainty (10% of period)
set_clock_uncertainty {period * 0.1:.3f} [get_clocks {design.clock_name}]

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


class GDSIIExporter:
    """Generates GDSII stream-out scripts."""

    @staticmethod
    def generate(pdk: PDKConfig, design: DesignParams) -> str:
        """Render open-PDK stream-out commands or a vendor-tool boundary."""
        if pdk.is_open_source:
            return textwrap.dedent(f"""\
# SC-NeuroCore GDSII Export — KLayout/Magic
# Merge standard cell GDS with routed DEF

# Option 1: KLayout
klayout -zz -rd design_name={design.top_module} \\
    -rd in_def={design.top_module}_final.def \\
    -rd in_gds="$PDK_ROOT/{pdk.pdk_type.value}/libs.ref/*/gds/*.gds" \\
    -rd seal_gds="" \\
    -rd out_gds={design.top_module}.gds \\
    -rm $OPENLANE_ROOT/scripts/klayout/def2gds.py

# Option 2: Magic
magic -dnull -noconsole << EOF
lef read {pdk.tech_lef}
lef read {pdk.lef_file}
def read {design.top_module}_final.def
load {design.top_module}
select top cell
expand
gds write {design.top_module}.gds
quit
EOF
""")
        return f"# GDSII export for {pdk.pdk_type.value}: use vendor stream-out\n"
