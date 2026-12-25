# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — ASIC CDC, power-grid, IO, and equivalence constraints

"""Generate auxiliary ASIC CDC, IR-drop, IO-placement, and LEC decks."""

from __future__ import annotations

import textwrap
from dataclasses import dataclass
from typing import List, Optional

from sc_neurocore.asic_flow.design import DesignParams
from sc_neurocore.asic_flow.pdk import PDKConfig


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
    """Generates IR drop analysis scripts for OpenROAD."""

    @staticmethod
    def generate(pdk: PDKConfig, design: DesignParams, toggle_rate: float = 0.1) -> str:
        """Render OpenROAD power-grid analysis at an input toggle fraction."""
        return textwrap.dedent(f"""\
# SC-NeuroCore IR Drop Analysis — OpenROAD
# Toggle rate: {toggle_rate:.2f}

# Read design
read_lef {pdk.tech_lef}
read_lef {pdk.lef_file}
read_def {design.top_module}_final.def
read_liberty {pdk.liberty_file}
read_sdc constraints_{design.top_module}.sdc

# Set activity
set_power_activity -input -activity {toggle_rate:.3f}

# Analyze IR drop
analyze_power_grid -net {design.power_nets[0]}
analyze_power_grid -net {design.power_nets[1]}

# Report
report_power_grid -net {design.power_nets[0]} -corner tt
""")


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
