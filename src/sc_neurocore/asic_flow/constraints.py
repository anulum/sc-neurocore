# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — ASIC CDC, power-grid, IO, and equivalence constraints

"""Generate auxiliary ASIC CDC, IR-drop, IO-placement, and LEC decks."""

from __future__ import annotations

import math
import textwrap
from dataclasses import dataclass
from typing import List, Optional

from sc_neurocore.asic_flow.decks import _refusal
from sc_neurocore.asic_flow.design import DesignParams
from sc_neurocore.asic_flow.liberty_corners import _PDK_DEFAULT_CORNERS
from sc_neurocore.asic_flow.pdk import PDKConfig
from sc_neurocore.asic_flow.signoff import SignoffCheckResult, _measured_values

#: Values that the supply analysis measures and :meth:`IRDropGenerator.evaluate_report` needs.
_SUPPLY_VALUES = (
    "cells",
    "cells_without_voltage",
    "cells_below_limit",
    "lowest_cell_voltage_v",
    "required_cell_voltage_v",
)


class CDCCheckGenerator:
    """Generates clock-domain crossing lint scripts."""

    @staticmethod
    def generate(design: DesignParams, clock_domains: Optional[List[str]] = None) -> str:
        """Render CDC checks for explicit domains or the design clock."""
        if clock_domains is None:
            clock_domains = [design.clock_name]
        domain_defs = "\n".join(f"create_clock -name {c} [get_ports {c}]" for c in clock_domains)
        return textwrap.dedent(f"""\
# SC-NeuroCore CDC Check
# Domains: {", ".join(clock_domains)}

{domain_defs}

# Report all clock-domain crossings
report_cdc -from [all_clocks] -to [all_clocks]
report_cdc -type async_reset
report_cdc -type reconvergence

# Check for missing synchronisers
check_cdc -severity error
""")


class IRDropGenerator:
    """Generates the static analysis of the supply grid for OpenROAD."""

    @staticmethod
    def generate(
        pdk: PDKConfig,
        design: DesignParams,
        toggle_rate: float = 0.1,
        minimum_supply_v: Optional[float] = None,
    ) -> str:
        """Render the script that measures the supply voltage of every cell after routing.

        The script reads the results ``<top>_final.def`` and ``<top>_final.spef`` of the
        layout step. It writes the voltage at every supply pin to
        ``ir_drop_<net>_<top>.csv`` and the summary to ``ir_drop_<top>.txt``. It ends with
        an error when a net has loose parts, when a cell has no measured supply or ground,
        or when the voltage between them is below the limit at any cell.

        The currents are averages over time. A peak at a clock edge can be far higher, and
        the resistance of the package and of the wires that lead to the ports is not part
        of the model.

        Parameters
        ----------
        pdk : PDKConfig
            Process with its files and its supply voltage.
        design : DesignParams
            Name of the design and its two power nets, the supply first. With any other
            number of nets the script only says so and ends with an error.
        toggle_rate : float, default=0.1
            How often each input changes in one clock cycle, on average.
        minimum_supply_v : Optional[float], default=None
            Lowest voltage that a cell may get. By default it is that of the slowest
            library with verified numbers, at which :class:`MultiCornerAnalysis` checks the
            timing. A process without such libraries needs a value here; otherwise the
            script only says so and ends with an error.

        Returns
        -------
        str
            Script for ``openroad -exit``.

        Raises
        ------
        ValueError
            The toggle rate is negative or not finite.
        """
        if not math.isfinite(toggle_rate) or toggle_rate < 0:
            raise ValueError(f"toggle_rate must be a finite number from 0, got {toggle_rate}")
        if len(design.power_nets) != 2:
            return _refusal(
                "the analysis needs one supply and one ground;"
                f" the design names {', '.join(design.power_nets) or 'none'}"
            )
        if minimum_supply_v is None:
            corners = _PDK_DEFAULT_CORNERS.get(pdk.pdk_type.value)
            if corners is None:
                return _refusal(
                    f"the process {pdk.pdk_type.value} has no verified libraries;"
                    " state minimum_supply_v"
                )
            minimum_supply_v = min(corner.voltage_v for corner in corners)
        supply, ground = design.power_nets
        top = design.top_module
        return f"""\
# SC-NeuroCore Static IR Drop — OpenROAD
{pdk.tcl_prologue}
set report ir_drop_{top}.txt
file delete $report ir_drop_{supply}_{top}.csv ir_drop_{ground}_{top}.csv

# The technology LEF states the resistance of the layers. The database of the layout step
# holds values that were fitted for thin signal wires.
read_lef {pdk.tech_lef}
read_lef {pdk.lef_file}
read_liberty {pdk.liberty_file}
read_def {top}_final.def
read_sdc constraints.sdc
set_propagated_clock [all_clocks]
read_spef {top}_final.spef

set_power_activity -input -activity {toggle_rate:g}
report_power -digits 6

foreach {{net voltage}} {{{supply} {pdk.voltage_v:g} {ground} 0}} {{
    set_pdnsim_net_voltage -net $net -voltage $voltage
    check_power_grid -net $net
    analyze_power_grid -net $net -voltage_file ir_drop_${{net}}_{top}.csv
}}

# The worst voltage at the pins of each cell on one net
proc worst_voltages {{file better}} {{
    set worst [dict create]
    set table [open $file r]
    gets $table
    while {{[gets $table row] >= 0}} {{
        # Cell, pin, layer, two coordinates and the voltage; a name may hold a comma
        set fields [split $row ,]
        set cell [join [lrange $fields 0 end-5] ,]
        set voltage [lindex $fields end]
        if {{![dict exists $worst $cell] || [expr "$voltage $better [dict get $worst $cell]"]}} {{
            dict set worst $cell $voltage
        }}
    }}
    close $table
    return $worst
}}
set supplies [worst_voltages ir_drop_{supply}_{top}.csv <]
set grounds [worst_voltages ir_drop_{ground}_{top}.csv >]

set cells 0
set unmeasured 0
set too_low 0
set lowest {pdk.voltage_v:g}
set weakest none
foreach cell [[ord::get_db_block] getInsts] {{
    incr cells
    set name [$cell getName]
    if {{![dict exists $supplies $name] || ![dict exists $grounds $name]}} {{
        incr unmeasured
        continue
    }}
    set voltage [expr {{[dict get $supplies $name] - [dict get $grounds $name]}}]
    if {{!($voltage >= {minimum_supply_v:g})}} {{ incr too_low }}
    if {{$voltage < $lowest}} {{
        set lowest $voltage
        set weakest $name
    }}
}}

set lowest [format %.6f $lowest]
set summary [open $report w]
puts $summary "cells $cells"
puts $summary "cells_without_voltage $unmeasured"
puts $summary "cells_below_limit $too_low"
puts $summary "lowest_cell_voltage_v $lowest"
puts $summary "required_cell_voltage_v {minimum_supply_v:g}"
close $summary
if {{$cells == 0 || $unmeasured || $too_low}} {{
    puts stderr "error: $unmeasured of $cells cells have no voltage, $too_low have too little"
    puts stderr "the lowest is $lowest V at $weakest"
    exit 1
}}
"""

    @staticmethod
    def evaluate_report(report: str) -> SignoffCheckResult:
        """Judge the values that the supply analysis measured.

        Parameters
        ----------
        report : str
            Contents of ``ir_drop_<top>.txt``: one name and one number in each line.

        Returns
        -------
        SignoffCheckResult
            Passed when every cell has a measured voltage and none is below the limit. A
            report that lacks a value, or states one twice, does not pass. The metric is the
            lowest voltage of a cell, and not a number when the report cannot be read.
        """
        values, unread = _measured_values(report, _SUPPLY_VALUES)
        if unread:
            return SignoffCheckResult(
                "IR drop", False, f"the report states no value for {', '.join(unread)}", math.nan
            )
        lowest = values["lowest_cell_voltage_v"]
        passed = (
            values["cells"] > 0.0
            and values["cells_without_voltage"] == 0.0
            and values["cells_below_limit"] == 0.0
            and lowest >= values["required_cell_voltage_v"] > 0.0
        )
        details = " ".join(f"{name}={values[name]:g}" for name in _SUPPLY_VALUES)
        return SignoffCheckResult("IR drop", passed, details, lowest)


@dataclass
class IOPin:
    """Specification for one IO pad."""

    name: str
    direction: str  # "input", "output", "inout"
    side: str = "N"  # N, S, E, W
    offset_um: float = 0.0
    layer: str = "met3"


@dataclass
class IOConstraintGenerator:
    """Generates IO placement constraint files."""

    @staticmethod
    def generate(pins: List[IOPin], design: DesignParams) -> str:
        """Render one OpenROAD ``place_pin`` command per supplied IO pin."""
        lines = [f"# IO Constraints for {design.top_module}"]
        for pin in pins:
            lines.append(
                f"place_pin -pin_name {pin.name} -layer {pin.layer} "
                f"-location {{{pin.offset_um} 0}} -side {pin.side}"
            )
        return "\n".join(lines) + "\n"

    @staticmethod
    def auto_assign(signal_names: List[str], sides: str = "NSEW") -> List[IOPin]:
        """Auto-assign pins to die edges round-robin."""
        pins = []
        for i, name in enumerate(signal_names):
            side = sides[i % len(sides)]
            pins.append(IOPin(name=name, direction="input", side=side, offset_um=float(i * 10)))
        return pins


class LECGenerator:
    """Generates the proof that routing kept the function of a synthesised netlist."""

    @staticmethod
    def generate(design: DesignParams, pdk: Optional[PDKConfig] = None) -> str:
        """Render the Yosys script that compares the synthesised with the routed netlist.

        Run it with ``yosys -s``. It ends with an error unless the proof is complete. Nets
        with the same name are compared as functions of the inputs and register outputs.
        Two registers count as one only with the same data, clock, reset and start value,
        so equal functions keep equal registers equal in every later cycle. A register
        without a start value is taken to start alike in both netlists.

        An open point is not yet a difference: logic that was rewritten around renamed nets
        can stay unproven. Timing and glitches are not judged.

        Parameters
        ----------
        design : DesignParams
            Design whose ``synth_<top>.v`` and ``<top>_final.v`` are compared.
        pdk : Optional[PDKConfig], default=None
            Process whose Liberty file gives the cells their functions. Without it both
            netlists must define every module they use.

        Returns
        -------
        str
            The Yosys script.
        """
        top = design.top_module
        library = ""
        if pdk is not None and pdk.liberty_file:
            library = f"read_liberty -ignore_miss_func -setattr keep_hierarchy {pdk.liberty_file}\n"

        def prepare(netlist: str, name: str) -> str:
            return f"""\
read_verilog {netlist}
setattr -mod -unset keep_hierarchy *
{library}hierarchy -check -top {top}
proc
# Join the design's own modules as the router names them, then open the library cells.
# The pins of registers keep their names and stand for their nets, whatever buffers a
# router adds. Those of gates get private names: a router may exchange equal inputs.
scratchpad -set flatten.separator /
flatten
rename -hide {top}/c:* */t:$_*FF* */t:$_*LATCH* %u %m %C %d
setattr -mod -unset keep_hierarchy *
flatten
memory_map
splitnets
opt_clean
# Refuse a netlist without outputs, a cell without a function, a net with two drivers or
# none, and a loop of gates. An unknown constant may take either value.
select -assert-min 1 {top}/o:*
select -assert-none {top}/t:* {top}/t:$* %d
check -assert {top}
setundef -anyseq {top}
design -stash {name}
"""

        return f"""\
# SC-NeuroCore LEC — Yosys equivalence check, run with: yosys -s
# Golden: synth_{top}.v
# Revised: {top}_final.v

{prepare(f"synth_{top}.v", "golden")}
{prepare(f"{top}_final.v", "revised")}
design -copy-from golden -as golden {top}
design -copy-from revised -as revised {top}

# Refuse different ports
miter -equiv golden revised interface
delete interface

# Compare the nets of equal name, and make one of two registers with equal inputs and start
equiv_make golden revised equiv
opt_merge
opt_clean

# Every other register output is free: the proof must hold for each value it can have
delete equiv/t:$*ff* equiv/t:$*FF* equiv/t:$*latch* equiv/t:$*LATCH*
equiv_simple
equiv_status -assert
"""
