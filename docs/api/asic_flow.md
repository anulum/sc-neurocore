# ASIC Flow

The ASIC-flow package materialises deterministic Yosys, OpenROAD, OpenSTA,
KLayout, Magic, and Netgen inputs for Sky130, GF180MCU, commercial-template,
and custom process configurations. It does not execute those external tools or
claim physical area, power, timing, DRC, LVS, or GDSII closure.

## Architecture

The historical `sc_neurocore.asic_flow.asic_flow` import remains available, but
implementation ownership is split by responsibility:

| Module | Responsibility |
| --- | --- |
| `liberty_corners` | verified Sky130 and GF180MCU Liberty corner tables and PVT descriptors |
| `pdk` | PDK presets, path resolution, installation checks, and validation |
| `physical` | layout rules of the open processes: site, layers, supply grid, clock buffers, wires |
| `design` | physical-design and stochastic-synthesis parameters |
| `decks` | Yosys, OpenROAD, SDC, and GDSII scripts |
| `signoff` | STA/DRC/LVS scripts, PVT corners, OCV, and summaries |
| `check_scripts` | texts of the DRC, LVS and clock-crossing scripts that every process shares |
| `constraints` | CDC, IR-drop, IO-placement, and equivalence scripts |
| `estimation` | deterministic pre-synthesis screening estimates |
| `flow` | complete deck generation, bundle writes, and evidence manifests |
| `hierarchy` | per-block synthesis and hard-macro top integration |
| `readiness` | evidence-derived tape-out checklist state |

The modules form an acyclic import graph. All 38 historical definitions retain
their original qualified names and pickle paths. The later classes for layout rules
are available there too. The package root intentionally
keeps the narrower one-command API:

```python
from sc_neurocore.asic_flow import ASICFlowBundle, generate_asic_flow_bundle
```

## Generate a bundle

```python
from sc_neurocore.asic_flow.asic_flow import DesignParams, generate_asic_flow_bundle

bundle = generate_asic_flow_bundle(
    "build/asic/sky130_demo",
    pdk_type="sky130",
    design=DesignParams(
        top_module="sc_neurocore_top",
        rtl_files=["rtl/top.sv"],
    ),
    pdk_root="/opt/pdks",
    require_pdk_files=True,
    n_neurons=32,
    n_synapses=512,
    bitstream_width=256,
    n_aer_ports=8,
    formal_evidence_artifacts=[
        "formal/sc_neurocore_top.sby",
        "formal/report.json",
    ],
)

print(bundle.manifest_path)
print(bundle.pdk_resolution.usable_for_synthesis)
```

The bundle contains nine generated flow files and
`asic_flow_manifest.json`. When `require_pdk_files=True`, missing Liberty,
cell-LEF, technology-LEF, setup, DRC, and LVS inputs are recorded rather than
hidden. Formal evidence is complete for a claim only when at least one proof
source (`.sby`, `.sv`, or `.sva`) and one report (`.json`, `.txt`, or `.log`)
are attached.

The manifest always reports `external_eda_executed: false` and
`physical_ppa_claim_allowed: false`. A downstream run must attach exact tool,
container, PDK revision, command, and signoff artefacts before physical claims
are made.

## Synthesise the design

`make synth` in the folder of the bundle starts `yosys -c synth.tcl` and keeps the
output in `logs/synth.log`. It writes `synth_<top>.v` and `synth_<top>.json`. When a
tool fails, its step fails too. Files that end in `.sv` are read as SystemVerilog.
Without `pdk_root`, the scripts name the process through `$PDK_ROOT`; the synthesis
script takes its value from the environment. The script sets `COLUMNS`, because Yosys
0.70 can wait without an end for its mapping tool when no terminal is known and `TMPDIR`
is a long path.

The names of the top module, the clock, the reset, the supply nets and the blocks, the cells
and layers of a process and the paths of all files go into Tcl, Make and shell scripts. Each
is one plain word, or `DesignParams`, `BlockConfig`, `PDKConfig` and `PhysicalRules` raise
`ScriptTextRefused`, a `ValueError`. Every generator asks again, so a field that was changed
later is checked too. Keep your sources and the process design kit in folders without blanks.

The settings of `DesignParams.sc_optimisation` act on whole words, before the design
is mapped to gates:

| Setting | Effect |
| --- | --- |
| `reduce_constant_widths` | drops the bits of an operator that its operands or its result never need (`wreduce`) |
| `share_stochastic_counters` | uses one operator for results that are never needed together (`share`, `opt_share`) |
| `preserve_lfsr_hierarchy` | keeps modules with `lfsr` in their name apart in the netlist |
| `abc_delay_margin` | part of the clock period that the mapping to cells may use |

The synthesis does not use the cells in `PDKConfig.excluded_cells`. For the two open
processes these are the cells that the process itself excludes, such as those between
power domains. Leaving cells out needs Yosys 0.39 or newer.

The synthesis ends with an error, and writes no netlist, when

- a cell stays without a counterpart in the library, such as a register that loads an
  input during its reset;
- a register has a start value but no reset. A cell starts with an unknown value, so
  the circuit would not start as the simulation does. The log names these registers.

*Added 2026-12-23:* the synthesis step of releases 4.0.0 to 4.3.0 never wrote a netlist.
The Makefile started the script as Tcl, but it was not Tcl, and it stopped at its first
command. `make` named only the missing folder `logs`; with that folder it reported
success. Started by hand as a Yosys script, it stopped at the option that keeps the seed
generators apart. Without that option it ran, but the other passes came after the mapping
to gates and left the netlist of a test design unchanged.

## Check the crossings between clocks

A design with more than one clock needs this check after synthesis. The bundle does not hold
the script, because it cannot know the clocks:

```python
from pathlib import Path

from sc_neurocore.asic_flow.asic_flow import CDCCheckGenerator, DesignParams, PDKConfig, PDKType

script = CDCCheckGenerator.generate(
    DesignParams(top_module="bridge"),
    clock_domains=["wr_clk", "rd_clk"],
    pdk=PDKConfig.from_pdk_type(PDKType.SKY130),
    gray_coded=["wr_cnt.*", "rd_cnt.*"],
)
Path("cdc_check.tcl").write_text(script, encoding="utf-8")
```

`sta -exit cdc_check.tcl` reads `synth_<top>.v` in OpenSTA and looks at every register input
that a register of another clock reaches. All clocks count as independent. A crossing is safe
when

- one register alone feeds the input, with nothing but buffers and inverters between them: a
  gate can glitch, and the other clock would sample the glitch. A latch that is open passes a
  glitch on, so the same holds for what a latch before the crossing reads;
- a second register of the same clock follows, and nothing else reads the first one. A latch
  passes on what it reads until it closes. It can therefore not be the second register, and
  as the first one it has to close before the second takes its value.

A register of another clock may not switch a clock on or off, neither through a gate nor
through a clock-gating cell: the clock could have a pulse that is too short. Synchronise the
signal first, then switch the clock with it.

A reset from another clock may begin at any time, but not end at any time. It needs a chain
of at least two registers that it clears and that a constant fills. The last register of the
chain is the reset for the new clock.

Bits that cross on their own can arrive in different cycles. The script therefore follows
each synchronised signal through all registers behind it, also through those that take a
value only now and then, and finds the places where signals of one clock meet again. The end
of a reset is such a signal too: a reader can see it one cycle before or after a bit that
changed with it. A place is reported once; behind it the signals are not followed further.
Signals of different clocks are not compared, because they share no cycle. **The script
therefore does not see when a bit meets a copy of itself that came over a third clock.**
The script does not compare the reset of a clock with the data of the registers that it
clears: nearly every register would be such a place.

The script cannot know which signals may meet. The design states it, with patterns for the
outputs of the registers from which the signals come. `*` fits any text and `?` one character.
A bracket begins a set of characters, so one that belongs to the name needs a backslash before
it, for example `r"wr_ptr\[*"`:

| Argument | Statement |
| --- | --- |
| `gray_coded` | only one of these bits changes at a time, so they may meet each other |
| `independent` | the design works when it sees this signal one cycle earlier or later than any other, so it may meet them all; the fill level of one queue beside that of another is an example |
| `held` | the value is steady while the other clock reads it, as in the memory of a queue; such a crossing needs no synchroniser, and the signals from which the value was made are followed through it |

A value in the memory of a queue also depends on the pointer that made room for it. Two queues
that are read together therefore need the statement for both pointers of one of them, for
example `independent=["left.*_cnt.*"]`.

No statement lets the copies of one bit meet that two synchronisers of a clock took over. A
pattern has to fit the names after synthesis: the highest bit of a Gray code equals that of
its binary counter, so Yosys keeps one register for both, under the name of the counter.
When several patterns of one kind fit a register, the first one counts. **The script does not
prove these statements.** It repeats them in the result, and refuses one that no crossing uses.

The result is `cdc_<top>.txt`:

| Line | Meaning |
| --- | --- |
| `registers`, `crossings` | registers of the design, and inputs of registers and clock switches that another clock reaches |
| `synchronised`, `held`, `unsafe` | how each crossing was judged |
| `converging` | places where synchronised signals of one clock meet and could disagree |
| `fault <register> from <registers>: <reason>` | one line for each unsafe crossing |
| `meeting <reader> reads <registers>` | one line for each such place |
| `stated <kind> <pattern> <number>` | the crossings for which a statement was used |
| `left_out` | what the script cannot see: the clock to which each input belongs, and a copy of a bit that comes over a third clock |

The script ends with an error when a crossing is unsafe or signals meet. It also does, and
writes no result, when a register has none of the stated clocks or two of them, a clock is
not a port, no crossing uses a statement, or the library lacks a cell or does not say what an
input of it does. `CDCCheckGenerator.evaluate_report` reads the result into a
`SignoffCheckResult`.

*Added 2026-12-23:* the script of releases 4.0.0 to 4.3.0 did not run. It read no netlist
and called two commands that neither OpenSTA nor OpenROAD has.

## Place and route

`make pnr` turns the netlist into a layout with OpenROAD, in two steps:

| Step | Reads | Writes |
| --- | --- | --- |
| `floorplan` | `synth_<top>.v`, `constraints.sdc` | `<top>_floorplan.odb`: rows, well taps, supply grid and ports |
| `pnr` | `<top>_floorplan.odb`, `constraints.sdc` | `<top>_final.odb`, `.def`, `.v` and `.spef`: placed cells, clock tree, wires and their resistance and capacitance |

The floorplan ends with an error when a cell does not reach the supply grid. The second
step first removes the results of an earlier run. It ends with an error, and writes none,
when the cells do not fit into the core or when the router leaves a design rule or an
antenna rule broken; `route_drc_<top>.rpt` names the places. These rules are those of the
technology LEF. They do not replace a check with the full rules of the process.

`die_area_um` and `core_area_um` of `DesignParams` state the corners of the die and of the core.
Two more settings are demands on them, and a floorplan that misses one is refused:
`io_margin_um` is the room that the core must leave to each edge of the die, and `aspect_ratio`
the height of the core over its width, within one percent. Without them any corners are taken.

The power grid joins one supply and one ground net to every cell. A design that names more
nets in `DesignParams.power_nets` is refused, because no cell would get the others.

Before a wire exists, OpenROAD estimates its resistance and capacitance from the length.
`PhysicalRules.wires` states both for each layer. The values of the presets come from the
platforms of OpenROAD-flow-scripts and include what neighbouring wires add. Without them the
technology LEF gives the values, and those are too small: for the neuron in SKY130 they
gave 44 % of the capacitance that was extracted after routing. The step then found no load
above its limit, and the check after routing found 35.

`make pnr THREADS=4` limits the threads of the router. Without it, the router uses all
processors.

Beside the files of a process, a layout needs names and numbers that no file states in one
place. Both open processes have them in `PDKConfig.physical_rules`. For another process,
state them yourself; without them, both scripts end at once and say so:

```python
from dataclasses import replace

from sc_neurocore.asic_flow.asic_flow import (
    PDKConfig,
    PDKType,
    PhysicalRules,
    PowerStraps,
    WireProperties,
)

rules = PhysicalRules(
    site="CoreSite",
    pin_layers=("Metal3", "Metal2"),
    signal_layers=("Metal2", "Metal5"),
    clock_layers=("Metal2", "Metal5"),
    wire_estimate_layers=("Metal2", "Metal5"),
    power_pins=("VDD",),
    ground_pins=("VSS",),
    rail_layer="Metal1",
    rail_width_um=0.44,
    straps=(PowerStraps("Metal5", 2.2, 2.0, 13.6, 75.6),),
    tie_high="cells_tiehi/L_HI",
    tie_low="cells_tielo/L_LO",
    clock_root_buffer="cells_buf_16",
    clock_buffers=("cells_buf_8", "cells_buf_4", "cells_buf_2"),
    antenna_diode="cells_antennanp",
    fill_cells=("cells_decap_*", "cells_fill_*"),
    extraction_rules=("/pdk/extraction.rules",),
    wires=(WireProperties("Metal2", 0.44, 0.169), WireProperties("Metal5", 0.44, 0.0857)),
)
process = replace(
    PDKConfig.from_pdk_type(PDKType.CUSTOM),
    liberty_file="/pdk/cells.lib",
    lef_file="/pdk/cells.lef",
    tech_lef="/pdk/technology.lef",
    cell_prefix="cells_",
    physical_rules=rules,
)
```

*Added 2026-12-23:* the layout steps of releases 4.0.0 to 4.3.0 did not work. The
floorplan script stopped at the first path of the process, never loaded the cells' timing,
and saved nothing. The next script started without a design. The numbers in both were those
of SKY130 for every process.

### State where the pins go

The floorplan step finds a place for every port. State the places yourself when the block
has to fit to its neighbours:

```python
from pathlib import Path

from sc_neurocore.asic_flow.asic_flow import DesignParams, IOConstraintGenerator, IOPin

pins = [
    IOPin("clk", "input", side="N", offset_um=100.0, layer="met2"),
    IOPin("spike_out", "output", side="E", offset_um=40.0, layer="met3"),
]
script = IOConstraintGenerator.generate(pins, DesignParams(top_module="sc_neurocore_top"))
Path("pins.tcl").write_text(script, encoding="utf-8")
```

`make floorplan` runs `pins.tcl` when it lies beside the other scripts, and then places the
remaining ports. An offset counts from the left end of the sides `N` and `S` and from the
lower end of `E` and `W`. Each pin gets the nearest routing track, at most half a pitch
away. `pins_<top>.txt` states both places.

The wires of a layer run in one direction, and those of a pin have to meet its side at a
right angle. For SKY130 that is `met2` for `N` and `S`, and `met3` for `E` and `W`. The
step does not choose another layer or side for you. It ends with an error, before it places
any pin, when

- the design has no such port, or the port has another direction;
- the wires of the layer run along the side;
- no track lies at the offset, or two pins need the same one;
- a side has fewer tracks than pins.

It also fails when a pin did not get its place, for example because another shape is there.

`IOConstraintGenerator.auto_assign` gives a list of ports places on the four sides in turn.
With the design and the process it shares each side of the die evenly and takes the layers
of the process.

*Added 2026-12-23:* the script of releases 4.0.0 to 4.3.0 did not run, because OpenROAD
refuses the option it used for the side.

## Check the timing

`constraints.sdc` states the clock, a budget of a quarter of the period for every input
and output, and the limits on slopes and fanout. Setup checks keep a tenth of the period in
reserve for the spread of the clock. Hold checks keep `DesignParams.hold_uncertainty_ns`,
because a slower clock gives them no more time. The reset is an input like the others:
its release is checked at each register. State when it is released, if you know it, in
nanoseconds after a clock edge:

```python
from sc_neurocore.asic_flow.asic_flow import DesignParams, PDKConfig, PDKType, SDCGenerator

design = DesignParams(top_module="sc_neurocore_top", reset_release_ns=(0.8, 2.5))
constraints = SDCGenerator.generate(PDKConfig.from_pdk_type(PDKType.SKY130), design)
```

The window applies to the edge that releases the reset. That is the rising edge of an active-low
reset. For an active-high one set `reset_active_low=False`, otherwise its release is checked
with the budget of an input and not with the window. The edge that starts the reset keeps that
budget.

No timing analysis can judge a reset that is released without regard to the clock. Such a
reset needs a synchroniser in front of the design.

`make sta` runs OpenSTA on the routed netlist `<top>_final.v` with its wires
`<top>_final.spef`. It writes the measured values to `timing_<top>.txt` and fails unless
all of them are met:

| Value | Met when |
| --- | --- |
| `setup_worst_slack_ns`, `setup_total_negative_slack_ns` | not negative: every signal arrives early enough, the release of the reset included (recovery) |
| `hold_worst_slack_ns`, `hold_total_negative_slack_ns` | not negative: no signal arrives too early, the release of the reset included (removal) |
| `drivers_without_wires` | 0: every wire that leads to a load has its resistance and capacitance |
| `constraints_complete` | 1: every input has a time, every register one clock, and no gates form a loop |
| `checked_endpoints` | at least 1 |
| `unchecked_endpoints` | 0: each data pin, reset pin and output has a check on both sides |
| `limit_violations` | 0: no slope, load or fanout exceeds its limit |

The count of unchecked endpoints matters because a constraint such as `set_false_path`
removes a path from every report, and the slacks that remain can all be met.
`SignoffGenerator.evaluate_timing_report` reads the file into a `SignoffCheckResult`. A
missing value never passes. `MultiCornerAnalysis.generate` writes a script that judges each
corner with its own library, in a file of its own, and fails when one corner is not met.
The wires are the same in all corners.

Two equal cells of one chip do not have exactly the same delay. `OCVConfig` states by which
factors they can differ, for cells and wires, on the way of a signal and in the clock tree:

```python
from sc_neurocore.asic_flow.asic_flow import (
    DesignParams,
    MultiCornerAnalysis,
    OCVConfig,
    PDKConfig,
    PDKType,
)

pdk = PDKConfig.from_pdk_type(PDKType.SKY130)
design = DesignParams(top_module="sc_neurocore_top")
script = MultiCornerAnalysis.generate(pdk, design, ocv=OCVConfig.conservative())
```

A setup check then takes the late factors for the signal and the clock that launches it,
and the early ones for the clock that captures it. A hold check takes them the other way
round. The part of the clock tree that both share is not counted twice. The setup and hold
times of the registers stay as the library states them. `SignoffGenerator.generate_sta_script`
takes the same argument. The script of `make sta` states no factors.

The factors are your choice. The presets of the processes state none.

*Added 2026-12-23:* the timing step of releases 4.0.0 to 4.3.0 did not work. The script
read a constraints file of another name than the bundle wrote, and OpenSTA refused a
command in it. The constraints removed the reset from the analysis, the totals covered
only late arrivals, the wires were not read, and nothing judged the result.

## Check the supply of every cell

The wires of the power grid have a resistance, so a cell far from the ports gets less than
the full voltage. `IRDropGenerator` writes the script that measures how much less after
routing:

```python
from pathlib import Path

from sc_neurocore.asic_flow.asic_flow import DesignParams, IRDropGenerator, PDKConfig, PDKType

pdk = PDKConfig.from_pdk_type(PDKType.SKY130)
script = IRDropGenerator.generate(pdk, DesignParams(top_module="sc_neurocore_top"), 0.1)
Path("ir_drop.tcl").write_text(script, encoding="utf-8")
```

Run it with `openroad -exit ir_drop.tcl` beside the results of `make pnr`. The third
argument states how often each input changes in one clock cycle, on average. The currents
follow from it, from the clock and from the wires. The script writes the voltage at every
supply pin to `ir_drop_<net>_<top>.csv` and the values below to `ir_drop_<top>.txt`. It
fails unless all of them are met:

| Value | Met when |
| --- | --- |
| `cells` | at least 1 |
| `cells_without_voltage` | 0: each placed cell has a measured supply and a measured ground |
| `cells_below_limit` | 0: no cell gets less than the limit between its supply and its ground |
| `lowest_cell_voltage_v` | at least `required_cell_voltage_v` |

The limit is the voltage of the slowest library with verified numbers, 1.60 V for SKY130 and
3.00 V for GF180MCU, because the timing is checked at that voltage. State another one with
`minimum_supply_v`. A process without such libraries needs one from you.
`IRDropGenerator.evaluate_report` reads the values into a `SignoffCheckResult`.

The analysis takes the average current of each cell. The peak at a clock edge can be far
higher, and the resistance of the package is not included. A design with more than one
supply and one ground net is refused.

*Added 2026-12-23:* the script of releases 4.0.0 to 4.3.0 did not run. It ended with a
command that OpenROAD does not have, and it read a constraints file of another name than
the bundle wrote.

## Prove that routing kept the function

`LECGenerator` writes a Yosys script that compares the synthesised netlist
`synth_<top>.v` with the routed netlist `<top>_final.v`:

```python
from pathlib import Path

from sc_neurocore.asic_flow.asic_flow import DesignParams, LECGenerator, PDKConfig, PDKType

pdk = PDKConfig.from_pdk_type(PDKType.SKY130).with_pdk_root("/opt/pdks")
script = LECGenerator.generate(DesignParams(top_module="sc_neurocore_top"), pdk)
Path("lec.ys").write_text(script, encoding="utf-8")
```

Run it with `yosys -s lec.ys` beside the two netlists. It ends with an error
unless every compared net is proven equal. The Liberty file of the process gives
the cells their functions; leave the process out only when the netlists define
all their modules themselves.

The proof does not walk through time. It compares nets of the same name as
functions of the inputs and the register outputs. Two registers count as one only
when they have the same data, clock, reset and start value. Equal functions then
keep equal registers equal in every later cycle, not only up to a chosen depth.

A router may resize cells, exchange equal inputs of a gate, add buffers and a
clock tree, and join modules. The proof accepts all of these. It refuses

- a register that starts, resets or is clocked differently;
- a net without a driver or with two, and a loop of gates;
- a cell whose function the library does not state, such as a memory macro;
- other ports, and a netlist without outputs.

An open point is not yet a difference. Logic that was rewritten around renamed
nets, or a memory written as an array, can stay unproven although it is equal. The
script judges neither timing nor glitches, and it takes a register without a start
value to start alike in both netlists.

A design with modules needs Yosys 0.49 or newer. Older versions cannot name joined
modules as the router does, so their points stay open.

## Write the masks

`make gdsii` writes `<top>.gds`, the drawing of the routed design, with KLayout. It reads
`<top>_final.def` and

- gives every wire, via and port the layer numbers of the process, from the file
  `PhysicalRules.layer_map`;
- puts the drawing of each cell in its place, from the file `PhysicalRules.cell_masks`;
- names each port on its own shape.

Both open processes state the two files. The masks use the database unit of the cells. The
same design gives the same file, byte for byte, because the file holds no date.

KLayout leaves out a layer without a number and draws an unknown cell as an empty one, both
without an error. The step ends with an error in both cases, and says which layer or cell
it is. An entry that is limited to one size, mask or voltage, such as `VIA:SIZE:0.1X0.1`,
does not count, because the other shapes could be lost. The step also fails when an input
file is absent, and it removes the masks of an earlier run first. For a process without the
two files the script only says so and fails. Use the tools of its vendor there.

Two cells of a library may stand side by side although a shape near the edge of each leaves
a gap that the process does not allow. The process then asks for one shape instead of two.
`PhysicalRules.closed_gaps` states such a layer and its limit, and the step fills every
narrower gap with a piece of its own. It changes no cell, and a gap of the limit stays open.
For SKY130 this is the nitride cut over contacts to poly, layer 95/20, below 0.27 µm (rule
`npc.2`). The library `sky130_fd_sc_hd` has 437 cells. Of the 763,876 ways to put two of
them side by side, each as drawn or mirrored, 170 leave such a gap: 150 of 0.16 µm and 20 of
0.255 µm. GF180MCU states no such layer. Two shapes that face each other only across a corner
stay as they are, and `make drc` refuses them.

The step does not fill empty areas with dummy metal. The rules of a process ask for that on
a whole chip, not on a block.

*Added 2026-12-23:* the script of releases 4.0.0 to 4.3.0 wrote no masks. It called a
script of OpenLane that the package does not hold, and then Magic without the layers of the
process, which failed and still ended without an error.

## Check the design rules

`make drc` runs the rule deck of the process on the masks, in KLayout, and writes the result
to `drc_<top>.txt`:

| Line | Meaning |
| --- | --- |
| `rules_checked` | number of rules in the report of the deck |
| `rules_broken`, `violations` | broken rules, and the places where they are broken |
| `violation <rule> <places>` | one line for each broken rule; `drc_<top>.lyrdb` shows the places in KLayout |
| `masks_sha256`, `deck_sha256` | digests of the two files that were compared |
| `left_out` | what the deck was told not to check |

The step fails when a rule is broken. It also fails, and writes no result, when the check did
not happen in full: the deck ended with an error or left no report, it judged another cell,
a group of its rules did not run, or the masks use another unit than 1 nm. The deck of
SKY130, for example, checks nothing and ends without an error when no group of rules is
switched on. `PhysicalRules.rule_deck` states the deck, its settings, and rules of each
group that the report has to name. `THREADS` limits the processors as in `make pnr`.

`SignoffGenerator.evaluate_drc_report` reads the result into a `SignoffCheckResult`, and
`SignoffGenerator.drc_violations` lists the broken rules. `SignoffSummary.drc_clean` needs
such a result in the field `drc`. An empty list of violations alone does not count as clean.

Two things stay open for the whole chip:

- **How much of it each layer covers.** Both processes ask for a least share of metal. A
  block alone does not reach it; dummy metal is added when the chip is complete. The deck
  of GF180MCU can check this, but the step leaves it out. The deck of SKY130 does not
  check it.
- **Antennas in SKY130.** Its deck has no rule for them. The router checks them with the
  limits of the technology LEF.

The deck of GF180MCU needs a newer KLayout than 0.28.16, which stops with an error. It ran
with 0.30.14. The deck of SKY130 ran with both.

*Added 2026-12-23:* the script of releases 4.0.0 to 4.3.0 checked nothing. It named a rule
deck only in a comment, and the manifest pointed to a file that the processes do not have.

## Compare the masks with the netlist

`make lvs` finds the circuit in the masks and compares it with the routed netlist, transistor
by transistor. The comparison deck of the process does this in KLayout. For it `make pnr` also
writes `<top>_final.cdl`, the netlist with the supply of every cell. The result is in
`lvs_<top>.txt`:

| Line | Meaning |
| --- | --- |
| `differences` | number of circuits, cells, nets and ports that differ |
| `circuits_compared` | kinds of cells that were compared, and the design |
| `cells_compared`, `nets_compared`, `ports_compared` | what was compared in the design itself |
| `difference <what> <masks> <netlist>` | one line for each circuit, net and port that differs, by both names; `None` stands for no partner |
| `not_compared <cell> <number>` | cells in which the deck finds no device, such as fill cells |
| `masks_sha256`, `netlist_sha256`, `cells_sha256`, `deck_sha256` | digests of the files that were used |
| `tool`, `left_out` | version of KLayout, and what the deck does not see |

`lvs_<top>.lvsdb` shows both circuits side by side in KLayout. The step fails when anything
differs: a short, an open wire, two ports with each other's name, an absent cell, or a
transistor of another size. The cells are compared as well, with the circuits of the library.

The step also fails, and writes no result, when the design was not compared as a whole. That
is so when a file is absent or cut off, the netlist does not hold the design, a cell or a
device is unknown, two nets differ only in capital letters, or the deck ends with an error,
compares another cell or leaves out a part. The script reads the result of the deck and does
not rely on its exit code: the deck of GF180MCU ends without an error when the circuits
differ.

Both decks join nets of the same name before they compare. A port that is drawn in two
pieces, each with the name, would look whole. The script therefore gives the deck a copy of
the masks in which each name of the design stands once, and such a gap is found.

`PhysicalRules.comparison_deck` states the deck, the circuits of the cells and how the deck
calls their devices. `SignoffGenerator.evaluate_lvs_report` reads the result into a
`SignoffCheckResult`; its `passed` is the value for `SignoffSummary.lvs_match`. `THREADS`
limits the processors as in `make pnr`.

In SKY130 the deck does not see antenna diodes, because it looks for a ring of contacts
around a diode and the antenna cell has none. The library also has two names for a narrow
transistor of the same drawing, which the deck cannot tell apart. The report says both.

*Added 2026-12-23:* the script of releases 4.0.0 to 4.3.0 compared nothing. It called a
program that Netgen does not install under that name, with a folder that the processes do
not have and a netlist that no step wrote.

## Polyglot boundary

Deck construction is typed text and filesystem orchestration, not a numerical
kernel. Earlier Rust, Go, Julia, and Mojo files named for `asic_flow` were
nonfunctional generated mirrors and have been removed. The maintained execution
boundary is the external EDA toolchain; no language-speed comparison is claimed
for removed code.

## Verification and benchmark evidence

With Yosys, OpenSTA, OpenROAD and KLayout installed, the focused suite of 886 tests covers
all 1,021 statements and 194 branches across the 14 package files. Synthesis and equivalence
run in Yosys, timing in OpenSTA, placement, routing and supply in OpenROAD, and the masks and
their checks in KLayout. Tests whose tool is missing are skipped.

The suite locks the historical facade, exclusive symbol ownership, the real
import DAG, pickle paths, package API, removed false mirrors, clock-port SDC exclusion,
verified per-PDK Sky130 and GF180MCU Liberty corner tables, fail-closed corner refusals,
and live benchmark hashes.

`benchmarks/bench_asic_flow.py` compares the package with an earlier commit over 30 interleaved cold processes (`--allow-output-change`,
`evidence_class: local_source_behaviour_change_diagnostics`). The committed
capture takes `286381c12`, the last published commit before the flow reached
checked masks. The candidate emits a deterministic 55,143-byte
canonical payload at SHA-256
`76245f7c68e5939c63425de01c5daf7a627a0fbce498c36df4a0a0ef97c22855` against the
10,535-byte baseline of that commit
(`7d604bbb4f2b37e4748b6df1336efdfc40ccc6d791936576c9de08b60b318d25`).
The committed capture used CPU affinity without exclusive isolation while the
workstation was under load, so its timing medians are local regression context,
not publishable throughput evidence.

### Recorded runs with the real tools

The hosted checks have no OpenROAD, OpenSTA or KLayout. For that reason,
`tests/fixtures/asic_flow_runs` holds one complete run for each open process. The design is
the neuron `hdl/sc_lif_neuron.v`, from its source to the checked masks:

| Result | SKY130 | GF180MCU |
| --- | --- | --- |
| Clock | 40 MHz | 16 MHz |
| Cells in the layout, fill cells included | 6,957 | 12,337 |
| Worst setup slack | 3.215 ns | 5.165 ns |
| Worst hold slack | 0.248 ns | 1.056 ns |
| Slew, load and fanout above a limit | 0 | 0 |
| Lowest supply voltage of a cell, and its limit | 1.793 V, 1.6 V | 3.292 V, 3.0 V |
| Design rules checked and broken | 236, 0 | 763, 0 |
| Cells compared with the netlist, and differences | 4,989, 0 | 7,345, 0 |

The timing holds for the typical library and the nominal wires of each process. A chip needs
the other corners as well. The runs prove the flow, not a chip that was manufactured.

Each record names the source, the scripts, the tools and the process files with their
digests. The rules of GF180MCU consist of several files, and the record has the digest of
the one that KLayout starts. Changed scripts or a changed source make a record invalid:

```bash
python -m tools.asic_flow_record --check
mkdir recorded
PDK_ROOT=/path/to/pdk python -m tools.asic_flow_record --run sky130 --folder recorded --threads 8
```

The first command needs no tool, and the tests of the repository run it too. The last one
fills the empty folder, makes a new record and prints it.

## API reference

::: sc_neurocore.asic_flow.asic_flow
