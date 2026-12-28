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
import re
from dataclasses import dataclass
from typing import List, Optional, Sequence

from sc_neurocore.asic_flow.check_scripts import CHECK_CROSSINGS
from sc_neurocore.asic_flow.decks import _refusal
from sc_neurocore.asic_flow.design import DesignParams
from sc_neurocore.asic_flow.liberty_corners import _PDK_DEFAULT_CORNERS
from sc_neurocore.asic_flow.pdk import PDKConfig
from sc_neurocore.asic_flow.physical import SKY130_PHYSICAL_RULES
from sc_neurocore.asic_flow.signoff import SignoffCheckResult, _measured_values

#: One pattern that stays one word between the braces of a Tcl list.
_ONE_WORD_IN_BRACES = re.compile(r"(?:[^\s{}\\]|\\[^\s{}])+")
#: Numbers that the script for crossings states and :meth:`CDCCheckGenerator.evaluate_report` needs.
_CROSSING_VALUES = ("registers", "crossings", "synchronised", "held", "unsafe", "converging")
#: Values that the supply analysis measures and :meth:`IRDropGenerator.evaluate_report` needs.
_SUPPLY_VALUES = (
    "cells",
    "cells_without_voltage",
    "cells_below_limit",
    "lowest_cell_voltage_v",
    "required_cell_voltage_v",
)


class CDCCheckGenerator:
    """Generates the check of signals that cross from one clock to another."""

    @staticmethod
    def generate(
        design: DesignParams,
        clock_domains: Optional[List[str]] = None,
        pdk: Optional[PDKConfig] = None,
        *,
        gray_coded: Sequence[str] = (),
        held: Sequence[str] = (),
        independent: Sequence[str] = (),
    ) -> str:
        """Render the script that judges every register input that another clock reaches.

        The script reads the synthesised netlist ``synth_<top>.v``. All clocks count as
        independent of each other. A crossing is safe when one register alone feeds the
        input, with nothing but buffers between them, and a second register of the same clock
        follows. When a latch feeds it, the same holds for what the latch reads. A reset from
        another clock needs a chain of two registers that it clears. No register of another
        clock may switch a clock on or off.

        Bits that cross on their own arrive in different cycles. The script therefore follows
        the synchronised signals through all registers behind them, and reports where signals
        of one clock meet again.

        The result is ``cdc_<top>.txt``: the number of registers and crossings, how they were
        judged, and one line for each fault. :meth:`evaluate_report` judges that file.

        Parameters
        ----------
        design : DesignParams
            Design whose netlist is checked.
        clock_domains : Optional[List[str]], default=None
            Ports of the clocks; by default the one clock of the design.
        pdk : Optional[PDKConfig], default=None
            Process whose Liberty file describes the cells of the netlist. Without it the
            script only says so and ends with an error.
        gray_coded : Sequence[str], default=()
            Patterns for the outputs of registers of which only one changes at a time, such as
            ``wr_pointer*``. Such bits may meet each other again, but each needs its
            synchroniser. The patterns are those of ``string match`` in Tcl: a bracket in a
            name needs a backslash before it.
        held : Sequence[str], default=()
            Patterns for the outputs of registers that the design holds steady while the
            other clock reads them, such as the memory of a queue.
        independent : Sequence[str], default=()
            Patterns for the outputs of registers that the design may see one cycle earlier
            or later than any other signal. They may meet the others, but each needs its
            synchroniser. The script does not prove any of the three statements. It lists
            them in the result, and refuses one that no crossing uses.

        Returns
        -------
        str
            Script for ``sta -exit``. It ends with an error when a crossing is not safe, or
            when a register has none of the clocks or more than one.

        Raises
        ------
        ValueError
            A clock or a pattern has a blank or a brace, or ends with a backslash.
        """
        design.check_texts()
        top = design.top_module
        header = f"# SC-NeuroCore clock crossings of {top} — OpenSTA, run with: sta -exit\n"
        if pdk is None or not pdk.liberty_file:
            return header + _refusal("the check needs a process with a Liberty file")
        pdk.check_texts()
        clocks = [design.clock_name] if clock_domains is None else clock_domains
        lists = {
            "clocks": clocks,
            "gray_coded": gray_coded,
            "held": held,
            "independent": independent,
        }
        for name, values in lists.items():
            for one in values:
                if not _ONE_WORD_IN_BRACES.fullmatch(one):
                    raise ValueError(f"{name}: {one!r} is not one pattern for names")
        settings = "".join(
            f"set {name} [list {' '.join(f'{{{one}}}' for one in values)}]\n"
            for name, values in lists.items()
        )
        return f"""\
{header}{pdk.tcl_prologue}
{settings}set report cdc_{top}.txt
file delete $report
read_liberty {pdk.liberty_file}
read_verilog synth_{top}.v
link_design -no_black_boxes {top}
{CHECK_CROSSINGS}"""

    @staticmethod
    def evaluate_report(report: str) -> SignoffCheckResult:
        """Judge the crossings that the script found.

        Parameters
        ----------
        report : str
            Contents of ``cdc_<top>.txt``.

        Returns
        -------
        SignoffCheckResult
            Passed when the design has registers, each crossing is synchronised or held, and
            no synchronised signals meet again. A report that lacks a number, or states one
            twice, does not pass. The metric is the number of faults, and not a number when
            the report cannot be read.
        """
        values, unread = _measured_values(report, _CROSSING_VALUES)
        if unread:
            return SignoffCheckResult(
                "CDC", False, f"the report states no value for {', '.join(unread)}", math.nan
            )
        faults = values["unsafe"] + values["converging"]
        judged = values["synchronised"] + values["held"] + values["unsafe"]
        passed = values["registers"] > 0.0 and judged == values["crossings"] and faults == 0.0
        details = " ".join(f"{name}={values[name]:g}" for name in _CROSSING_VALUES)
        return SignoffCheckResult("CDC", passed, details, faults)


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
        pdk.check_texts()
        design.check_texts()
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
    """Place of one port on the edge of the die.

    Attributes
    ----------
    name : str
        Port of the design; a bit of a bus as ``name[3]``.
    direction : str
        ``input``, ``output`` or ``inout``, which the port has to be, or an empty text when
        the design decides.
    side : str, default="N"
        ``N``, ``S``, ``E`` or ``W``.
    offset_um : float, default=0.0
        Distance in micrometres along the edge, from its left or its lower end.
    layer : str, default="met3"
        Metal layer whose wires meet the edge at a right angle.
    """

    name: str
    direction: str
    side: str = "N"
    offset_um: float = 0.0
    layer: str = "met3"


_PLACE_PINS = """\
proc place_stated_pins {top pins} {
    set report pins_$top.txt
    file delete $report
    set block [ord::get_db_block]
    set units [$block getDbUnitsPerMicron]
    set die [$block getDieArea]

    # Find the track of every pin and all faults before the first pin is placed
    set faults {}
    set places {}
    set taken [dict create]
    set asked [dict create]
    foreach pin $pins {
        lassign $pin name direction side layer_name offset
        set port [$block findBTerm $name]
        set layer [[ord::get_db_tech] findLayer $layer_name]
        if {$port eq "NULL"} {
            lappend faults "the design has no port $name"
            continue
        }
        set actual [string tolower [$port getIoType]]
        if {$direction ni [list "" $actual]} {
            lappend faults "port $name is of type $actual, not $direction"
        }
        if {$layer eq "NULL"} {
            lappend faults "the process has no layer $layer_name for pin $name"
            continue
        }
        set upright [expr {$side in {N S}}]
        if {[$layer getDirection] ne ($upright ? "VERTICAL" : "HORIZONTAL")} {
            lappend faults "wires on $layer_name run along side $side of pin $name"
            continue
        }
        if {$upright} {
            set tracks [[$block findTrackGrid $layer] getGridX]
            set first [$die xMin]
            set last [$die xMax]
        } else {
            set tracks [[$block findTrackGrid $layer] getGridY]
            set first [$die yMin]
            set last [$die yMax]
        }
        # A pin is as wide as a wire and lies inside the die
        set half [expr {[$layer getWidth] / 2}]
        set usable {}
        foreach track $tracks {
            if {$track - $half >= $first && $track + $half <= $last} { lappend usable $track }
        }
        dict incr asked "$side $layer_name"
        dict set holds "$side $layer_name" [llength $usable]

        set wanted [expr {$first + round($offset * $units)}]
        set nearest ""
        foreach track $usable {
            if {$nearest eq "" || abs($track - $wanted) < abs($nearest - $wanted)} {
                set nearest $track
            }
        }
        if {$nearest eq "" || 2 * abs($nearest - $wanted) > [$layer getPitch]} {
            lappend faults "side $side has no track on $layer_name at $offset um for pin $name"
            continue
        }
        if {[dict exists $taken "$side $layer_name $nearest"]} {
            set other [dict get $taken "$side $layer_name $nearest"]
            lappend faults "pins $other and $name need the same track on side $side"
            continue
        }
        dict set taken "$side $layer_name $nearest" $name
        lappend places [list $name $side $layer_name $offset $nearest]
    }
    dict for {edge count} $asked {
        if {$count > [dict get $holds $edge]} {
            lassign $edge side layer_name
            set room [dict get $holds $edge]
            set faults [linsert $faults 0 \
                "side $side has $room tracks on $layer_name for $count pins"]
        }
    }
    if {[llength $faults]} {
        foreach fault $faults { puts stderr "error: $fault" }
        exit 1
    }

    foreach place $places {
        lassign $place name side layer_name offset track
        set along [expr {double($track) / $units}]
        switch $side {
            N { set location [list $along [expr {double([$die yMax]) / $units}]] }
            S { set location [list $along [expr {double([$die yMin]) / $units}]] }
            E { set location [list [expr {double([$die xMax]) / $units}] $along] }
            W { set location [list [expr {double([$die xMin]) / $units}] $along] }
        }
        place_pin -pin_name $name -layer $layer_name -location $location -force_to_die_boundary
    }

    # The tool moves a pin that meets something else, so look where each one is
    set output [open $report w]
    foreach place $places {
        lassign $place name side layer_name offset track
        set shapes {}
        foreach pin [[$block findBTerm $name] getBPins] { lappend shapes {*}[$pin getBoxes] }
        set shape [lindex $shapes 0]
        switch $side {
            N { set at_edge [expr {[$shape yMax] == [$die yMax]}] }
            S { set at_edge [expr {[$shape yMin] == [$die yMin]}] }
            E { set at_edge [expr {[$shape xMax] == [$die xMax]}] }
            W { set at_edge [expr {[$shape xMin] == [$die xMin]}] }
        }
        if {$side in {N S}} {
            set middle [expr {([$shape xMin] + [$shape xMax]) / 2}]
        } else {
            set middle [expr {([$shape yMin] + [$shape yMax]) / 2}]
        }
        set on_layer [expr {[[$shape getTechLayer] getName] eq $layer_name}]
        if {[llength $shapes] != 1 || !$at_edge || !$on_layer || $middle != $track} {
            lappend faults "the place of pin $name on side $side is not free"
        }
        puts $output "$name $side $layer_name $offset [expr {double($track) / $units}]"
    }
    close $output
    if {[llength $faults]} {
        file delete $report
        foreach fault $faults { puts stderr "error: $fault" }
        exit 1
    }
}
"""


@dataclass
class IOConstraintGenerator:
    """Generates the script that puts ports at stated places on the edge of the die."""

    @staticmethod
    def generate(pins: List[IOPin], design: DesignParams) -> str:
        """Render the script that places the given pins and checks where they are.

        Write it as ``pins.tcl`` beside the scripts of the flow. The floorplan step runs it
        and then finds a place for every other port. Each pin gets the track nearest to its
        offset. The script writes name, side, layer, offset and track of each pin to
        ``pins_<top>.txt``, both places in micrometres.

        It ends with an error before it places anything when a side has fewer tracks than
        pins, when two pins need the same track, when no track lies within half a pitch of
        an offset, when the wires of a layer run along the side instead of to it, or when a
        port does not exist or has another direction. It also ends with an error when a pin
        does not get its place, for example because a supply strap ends there.

        Parameters
        ----------
        pins : List[IOPin]
            The ports with a place.
        design : DesignParams
            Name of the design.

        Returns
        -------
        str
            Tcl for OpenROAD with the floorplan loaded.

        Raises
        ------
        ValueError
            A pin is stated twice, or its name, direction, side, offset or layer cannot
            describe a place.
        """
        design.check_texts()
        rows = []
        names = set()
        for pin in pins:
            for text in (pin.name, pin.layer):
                if not re.fullmatch(r"[^\s{}\\\"$;]+", text):
                    raise ValueError(f"{text!r} is not the name of a port or a layer")
            if pin.name in names:
                raise ValueError(f"pin {pin.name} is stated twice")
            names.add(pin.name)
            if pin.direction not in ("", "input", "output", "inout"):
                raise ValueError(f"pin {pin.name} has the direction {pin.direction!r}")
            if pin.side not in ("N", "S", "E", "W"):
                raise ValueError(f"pin {pin.name} is on side {pin.side!r}, not N, S, E or W")
            if not math.isfinite(pin.offset_um) or pin.offset_um < 0:
                raise ValueError(f"pin {pin.name} is {pin.offset_um} um from the end of its side")
            rows.append(
                f"    {{{pin.name} {{{pin.direction}}} {pin.side} {pin.layer} {pin.offset_um:g}}}\n"
            )
        return f"""\
# SC-NeuroCore pins of {design.top_module} — OpenROAD, run by floorplan.tcl
{_PLACE_PINS}
# Name, direction, side, layer, and distance along the side in micrometres
place_stated_pins {design.top_module} {{
{"".join(rows)}}}
"""

    @staticmethod
    def auto_assign(
        signal_names: List[str],
        sides: str = "NSEW",
        design: Optional[DesignParams] = None,
        pdk: Optional[PDKConfig] = None,
    ) -> List[IOPin]:
        """Give the signals places on the sides in turn.

        Parameters
        ----------
        signal_names : List[str]
            Ports of the design.
        sides : str, default="NSEW"
            The sides to use, each as one letter of ``NSEW``.
        design : Optional[DesignParams], default=None
            Design whose die the pins share evenly, side by side. Without it, each signal is
            10 um further along its side than the signal before it on the other sides.
        pdk : Optional[PDKConfig], default=None
            Process whose ``physical_rules`` name the layer for each side. Without it the
            layers are those of SKY130.

        Returns
        -------
        List[IOPin]
            One pin for each signal, in the same order, without a direction.

        Raises
        ------
        ValueError
            ``sides`` is empty or holds another letter, or the process has no
            ``physical_rules``.
        """
        if not sides or not set(sides) <= set("NSEW"):
            raise ValueError(f"sides must be letters of NSEW, got {sides!r}")
        rules = SKY130_PHYSICAL_RULES if pdk is None else pdk.physical_rules
        if rules is None:
            raise ValueError("the process has no physical_rules to name the layers of the pins")
        beside, across = rules.pin_layers
        placed = [sides[i % len(sides)] for i in range(len(signal_names))]
        pins = []
        for i, (name, side) in enumerate(zip(signal_names, placed)):
            offset = i * 10.0
            if design is not None:
                edge = design.die_width_um if side in "NS" else design.die_height_um
                offset = edge * (placed[:i].count(side) + 1) / (placed.count(side) + 1)
            layer = across if side in "NS" else beside
            pins.append(IOPin(name=name, direction="", side=side, offset_um=offset, layer=layer))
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
        design.check_texts()
        top = design.top_module
        library = ""
        if pdk is not None and pdk.liberty_file:
            pdk.check_texts()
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
