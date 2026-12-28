# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Layout rules of the open processes

"""Describe what a layout must know about a process beside its LEF and Liberty files."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

from sc_neurocore._script_text import script_path, script_pattern, script_word

#: Beginning of a path that each script completes from the environment.
PDK_ROOT = "$PDK_ROOT/"


@dataclass(frozen=True)
class RoutingTracks:
    """Position of the routing tracks of one layer, in micrometres.

    Attributes
    ----------
    layer : str
        Name of the layer in the technology LEF.
    offset_um : float
        Distance of the first track from the left and lower edge of the die.
    pitch_um : float
        Distance between two tracks.
    """

    layer: str
    offset_um: float
    pitch_um: float


@dataclass(frozen=True)
class PowerStraps:
    """Repeated pairs of a power and a ground strap on one layer, in micrometres.

    Attributes
    ----------
    layer : str
        Name of the layer in the technology LEF.
    width_um : float
        Width of each strap.
    spacing_um : float
        Gap between the power strap and the ground strap of a pair.
    offset_um : float
        Distance of the first strap from the edge of the core.
    pitch_um : float
        Distance between two pairs.
    """

    layer: str
    width_um: float
    spacing_um: float
    offset_um: float
    pitch_um: float


@dataclass(frozen=True)
class WireProperties:
    """What a wire on one layer adds to its net for each micrometre.

    Attributes
    ----------
    layer : str
        Name of the layer in the technology LEF.
    resistance_ohm_per_um : float
        Resistance in ohms for each micrometre.
    capacitance_ff_per_um : float
        Capacitance in femtofarads for each micrometre, the neighbours included.
    """

    layer: str
    resistance_ohm_per_um: float
    capacitance_ff_per_um: float


@dataclass(frozen=True)
class ClosedGap:
    """Drawing layer on which a narrow gap between two cells has to be closed.

    Cells of a library may stand side by side although a shape near the edge of each leaves
    less room than the process allows. The process then asks for one shape instead of two.

    Attributes
    ----------
    layer : Tuple[int, int]
        Layer and purpose in the GDSII file.
    below_um : float
        Least distance of two shapes that stay apart, in micrometres. A gap of this width
        is left open.
    """

    layer: Tuple[int, int]
    below_um: float


@dataclass(frozen=True)
class RuleDeck:
    """Design rules of a process as a KLayout script, and how that script is called.

    Attributes
    ----------
    script : str
        File with the rules.
    settings : Tuple[Tuple[str, str], ...]
        Name and value of each variable that the script needs beside the ones below.
    expected_rules : Tuple[str, ...]
        Rules that the report has to name, one at least of every group that the settings
        switch on. A script that skips a group ends without an error.
    left_out : str
        What the settings leave unchecked, in words for the report.
    masks_setting : str, default="input"
        Variable that takes the path of the masks.
    report_setting : str, default="report"
        Variable that takes the path of the report.
    top_setting : str, default="top_cell"
        Variable that takes the name of the top cell.
    threads_setting : str, default="threads"
        Variable that takes the number of threads.
    """

    script: str
    settings: Tuple[Tuple[str, str], ...]
    expected_rules: Tuple[str, ...]
    left_out: str
    masks_setting: str = "input"
    report_setting: str = "report"
    top_setting: str = "top_cell"
    threads_setting: str = "threads"


@dataclass(frozen=True)
class CircuitDevice:
    """One kind of device, as the cell library and as a comparison deck describe it.

    Attributes
    ----------
    model : str
        Model in the circuits of the cell library.
    letter : str
        First letter that the deck expects in the name of such a device.
    deck_model : str
        Model by which the deck knows it.
    sizes : Tuple[Tuple[str, str, float], ...]
        Each size in the library, its name for the deck, and the factor that turns the number
        of the library into metres or square metres.
    """

    model: str
    letter: str
    deck_model: str
    sizes: Tuple[Tuple[str, str, float], ...]


@dataclass(frozen=True)
class ComparisonDeck:
    """KLayout script that finds the circuit in the masks and compares it with a netlist.

    Attributes
    ----------
    script : str
        File with the script.
    cell_circuits : str
        SPICE file with the circuit of every cell.
    devices : Tuple[CircuitDevice, ...]
        Every kind of device that these circuits hold and the script finds.
    settings : Tuple[Tuple[str, str], ...]
        Name and value of each variable that the script needs beside the ones below.
    left_out : str
        What the comparison does not see, in words for the report.
    unseen : Tuple[str, ...], default=()
        Models of the cell library that the script does not find in the masks.
    markers : Tuple[Tuple[Tuple[int, int], Tuple[int, int]], ...], default=()
        Layer and purpose of a marker in the cell library, and those under which the deck
        looks for it. The deck gets a copy of the masks with both.
    masks_setting : str, default="input"
        Variable that takes the path of the masks.
    netlist_setting : str, default="schematic"
        Variable that takes the path of the netlist.
    report_setting : str, default="report"
        Variable that takes the path of the result.
    top_setting : str, default="topcell"
        Variable that takes the name of the top cell.
    threads_setting : str, default=""
        Variable that takes the number of threads; empty for a script without one.
    ground_setting : str, default=""
        Variable that takes the net of the substrate; empty for a script without one.
    """

    script: str
    cell_circuits: str
    devices: Tuple[CircuitDevice, ...]
    settings: Tuple[Tuple[str, str], ...]
    left_out: str
    unseen: Tuple[str, ...] = ()
    markers: Tuple[Tuple[Tuple[int, int], Tuple[int, int]], ...] = ()
    masks_setting: str = "input"
    netlist_setting: str = "schematic"
    report_setting: str = "report"
    top_setting: str = "topcell"
    threads_setting: str = ""
    ground_setting: str = ""


@dataclass(frozen=True)
class PhysicalRules:
    """Names and numbers of a process that place-and-route needs.

    Cell names are complete; those of fill cells may hold ``*`` for any characters.

    Attributes
    ----------
    site : str
        Placement site of the cells.
    pin_layers : Tuple[str, str]
        Layer of the ports on the left and right edge, then of those on the other two.
    signal_layers : Tuple[str, str]
        Lowest and highest layer for signals.
    clock_layers : Tuple[str, str]
        Lowest and highest layer for the clock.
    wire_estimate_layers : Tuple[str, str]
        Layers whose resistance and capacitance stand for a signal and for a clock wire
        until the wires exist.
    power_pins : Tuple[str, ...]
        Pins that every cell connects to the supply, the supply rail first.
    ground_pins : Tuple[str, ...]
        Pins that every cell connects to ground, the ground rail first.
    rail_layer : str
        Layer of the rails along the rows of cells.
    rail_width_um : float
        Width of these rails in micrometres.
    straps : Tuple[PowerStraps, ...]
        Straps above the rails, the lower layer first.
    tie_high : str
        Cell and pin that give a constant one, as ``cell/pin``.
    tie_low : str
        Cell and pin that give a constant zero, as ``cell/pin``.
    clock_root_buffer : str
        Buffer at the root of the clock tree.
    clock_buffers : Tuple[str, ...]
        Buffers in the rest of the clock tree.
    antenna_diode : str
        Cell that protects a gate from the charge of a long wire.
    fill_cells : Tuple[str, ...]
        Cells for the gaps between the others.
    extraction_rules : Tuple[str, ...]
        Files with the rules that give the wires their resistance and capacitance. The
        first one that is installed is used.
    end_cap : str, default=""
        Cell at both ends of each row; empty for a process without one.
    well_tap : str, default=""
        Cell that connects the wells; empty when every cell does so itself.
    well_tap_distance_um : float, default=0.0
        Greatest distance from a cell to its well tap in micrometres.
    tracks : Tuple[RoutingTracks, ...], default=()
        Tracks of every routing layer; empty when the technology LEF states them.
    wires : Tuple[WireProperties, ...], default=()
        Resistance and capacitance that the estimate takes for each layer. When it is empty
        the technology LEF gives them, which leaves out what a wire shares with its
        neighbours.
    cell_masks : str, default=""
        GDSII file with the drawing of every cell; without it no masks are written.
    layer_map : str, default=""
        File that gives each layer of the LEF its numbers in a GDSII file, in the form that
        KLayout reads; without it no masks are written.
    closed_gaps : Tuple[ClosedGap, ...], default=()
        Layers of the masks on which narrow gaps are closed.
    rule_deck : Optional[RuleDeck], default=None
        Design rules of the process for KLayout; without them the masks are not checked.
    comparison_deck : Optional[ComparisonDeck], default=None
        Script of the process that finds the circuit in the masks; without it they are not
        compared with the netlist.
    """

    site: str
    pin_layers: Tuple[str, str]
    signal_layers: Tuple[str, str]
    clock_layers: Tuple[str, str]
    wire_estimate_layers: Tuple[str, str]
    power_pins: Tuple[str, ...]
    ground_pins: Tuple[str, ...]
    rail_layer: str
    rail_width_um: float
    straps: Tuple[PowerStraps, ...]
    tie_high: str
    tie_low: str
    clock_root_buffer: str
    clock_buffers: Tuple[str, ...]
    antenna_diode: str
    fill_cells: Tuple[str, ...]
    extraction_rules: Tuple[str, ...]
    end_cap: str = ""
    well_tap: str = ""
    well_tap_distance_um: float = 0.0
    tracks: Tuple[RoutingTracks, ...] = ()
    wires: Tuple[WireProperties, ...] = ()
    cell_masks: str = ""
    layer_map: str = ""
    closed_gaps: Tuple[ClosedGap, ...] = ()
    rule_deck: Optional[RuleDeck] = None
    comparison_deck: Optional[ComparisonDeck] = None

    def __post_init__(self) -> None:
        """Refuse names and paths that could add a command to a script of the flow.

        Layers, pins and cells are plain words, fill cells may hold ``*``, and a file is one
        plain path that may begin with ``$PDK_ROOT/``. Any other text raises
        ``ScriptTextRefused``, a ``ValueError``.
        """
        layers = [*self.pin_layers, *self.signal_layers, *self.clock_layers]
        layers += [*self.wire_estimate_layers, self.rail_layer]
        layers += [strap.layer for strap in self.straps]
        layers += [track.layer for track in self.tracks]
        layers += [wire.layer for wire in self.wires]
        cells = [self.site, self.clock_root_buffer, *self.clock_buffers, self.antenna_diode]
        cells += [name for name in (self.end_cap, self.well_tap) if name]
        for layer in layers:
            script_word(layer, "layer")
        for pin in (*self.power_pins, *self.ground_pins):
            script_word(pin, "supply pin")
        for cell in cells:
            script_word(cell, "cell or site")
        for cell_and_pin in (self.tie_high, self.tie_low):
            script_path(cell_and_pin, "pin of a tie cell")
        for name in self.fill_cells:
            script_pattern(name, "fill cell")
        files = [*self.extraction_rules, self.cell_masks, self.layer_map]
        for deck in (self.rule_deck, self.comparison_deck):
            files += [deck.script] if deck else []
        files += [self.comparison_deck.cell_circuits] if self.comparison_deck else []
        for path in filter(None, files):
            script_path(path, "file of the process", root=PDK_ROOT)


# From sky130/librelane of open_pdks @ b0092e12b440ac400e912f06af5d9c849930409d. The straps
# are those of the platform sky130hd in OpenROAD-flow-scripts, which also fit a small core;
# so are the wires, from its setRC.tcl @ 37646784833b4781400bfda391b2abda2b5c8ded. The closed
# gap is the rule npc.2 of the rule deck below, for the nitride cut over contacts to poly.
SKY130_PHYSICAL_RULES = PhysicalRules(
    site="unithd",
    pin_layers=("met3", "met2"),
    signal_layers=("met1", "met5"),
    clock_layers=("met3", "met5"),
    wire_estimate_layers=("met1", "met3"),
    power_pins=("VPWR", "VPB"),
    ground_pins=("VGND", "VNB"),
    rail_layer="met1",
    rail_width_um=0.48,
    straps=(
        PowerStraps("met4", 1.6, 11.97, 13.57, 27.14),
        PowerStraps("met5", 1.6, 12.0, 13.6, 27.2),
    ),
    tie_high="sky130_fd_sc_hd__conb_1/HI",
    tie_low="sky130_fd_sc_hd__conb_1/LO",
    clock_root_buffer="sky130_fd_sc_hd__clkbuf_16",
    clock_buffers=(
        "sky130_fd_sc_hd__clkbuf_8",
        "sky130_fd_sc_hd__clkbuf_4",
        "sky130_fd_sc_hd__clkbuf_2",
    ),
    antenna_diode="sky130_fd_sc_hd__diode_2",
    fill_cells=("sky130_fd_sc_hd__decap_*", "sky130_fd_sc_hd__fill_*"),
    extraction_rules=(
        "$PDK_ROOT/sky130A/libs.tech/librelane/rules.openrcx.sky130A.nom.calibre",
        "$PDK_ROOT/sky130A/libs.tech/openlane/rules.openrcx.sky130A.nom.calibre",
    ),
    end_cap="sky130_fd_sc_hd__decap_3",
    well_tap="sky130_fd_sc_hd__tapvpwrvgnd_1",
    well_tap_distance_um=13.0,
    wires=(
        WireProperties("met1", 1.20565, 0.172375),
        WireProperties("met2", 1.22132, 0.136233),
        WireProperties("met3", 0.166281, 0.214962),
        WireProperties("met4", 0.168093, 0.148128),
        WireProperties("met5", 0.0183558, 0.154087),
    ),
    cell_masks="$PDK_ROOT/sky130A/libs.ref/sky130_fd_sc_hd/gds/sky130_fd_sc_hd.gds",
    layer_map="$PDK_ROOT/sky130A/libs.tech/klayout/tech/sky130A.map",
    closed_gaps=(ClosedGap(layer=(95, 20), below_um=0.27),),
    rule_deck=RuleDeck(
        script="$PDK_ROOT/sky130A/libs.tech/klayout/drc/sky130A_mr.drc",
        settings=(("feol", "true"), ("beol", "true"), ("offgrid", "true")),
        expected_rules=("nwell.1", "poly.1a", "li.1", "m1.1", "via4.1", "m5.1", "m1_OFFGRID"),
        left_out="how much of the chip each metal covers, the seal ring, and antennas",
        threads_setting="thr",
    ),
    # The library writes widths and lengths in units of 1e-6 um. The deck looks for a diode
    # inside a ring of substrate contacts, which the antenna cell of the library does not have.
    # The tie cells hold resistors of polysilicon under the marker 66/15, which the
    # technology file of Magic in the same release reads as one; the deck looks at 66/13.
    comparison_deck=ComparisonDeck(
        script="$PDK_ROOT/sky130A/libs.tech/klayout/lvs/sky130.lvs",
        cell_circuits="$PDK_ROOT/sky130A/libs.ref/sky130_fd_sc_hd/spice/sky130_fd_sc_hd.spice",
        devices=tuple(
            CircuitDevice(
                f"sky130_fd_pr__{model}",
                letter,
                f"sky130_fd_pr__{known}",
                (("w", "W", 1e-6), ("l", "L", 1e-6)),
            )
            for model, letter, known in (
                ("nfet_01v8", "M", "nfet_01v8"),
                ("special_nfet_01v8", "M", "nfet_01v8"),
                ("pfet_01v8_hvt", "M", "pfet_01v8_hvt"),
                ("special_pfet_01v8_hvt", "M", "pfet_01v8_hvt"),
                ("res_generic_po", "R", "res_generic_po"),
            )
        ),
        settings=(("run_mode", "deep"), ("schematic_simplify", "true")),
        left_out=(
            "antenna diodes, and whether a narrow transistor is the one that the library"
            " calls special"
        ),
        unseen=("sky130_fd_pr__diode_pw2nd_05v5",),
        markers=(((66, 15), (66, 13)),),
        threads_setting="thr",
        ground_setting="lvs_sub",
    ),
)

# From gf180mcu/librelane of open_pdks @ b0092e12b440ac400e912f06af5d9c849930409d; the wires
# from setRC.tcl of the platform gf180 in OpenROAD-flow-scripts
# @ f37895e9ef53f3bcd7c3cce211cfd516489ef95c.
GF180MCU_PHYSICAL_RULES = PhysicalRules(
    site="GF018hv5v_mcu_sc7",
    pin_layers=("Metal3", "Metal2"),
    signal_layers=("Metal2", "Metal5"),
    clock_layers=("Metal2", "Metal5"),
    wire_estimate_layers=("Metal2", "Metal4"),
    power_pins=("VDD", "VNW"),
    ground_pins=("VSS", "VPW"),
    rail_layer="Metal1",
    rail_width_um=0.6,
    straps=(
        PowerStraps("Metal4", 1.6, 1.7, 16.32, 153.6),
        PowerStraps("Metal5", 1.6, 1.7, 16.65, 153.18),
    ),
    tie_high="gf180mcu_fd_sc_mcu7t5v0__tieh/Z",
    tie_low="gf180mcu_fd_sc_mcu7t5v0__tiel/ZN",
    clock_root_buffer="gf180mcu_fd_sc_mcu7t5v0__clkbuf_16",
    clock_buffers=(
        "gf180mcu_fd_sc_mcu7t5v0__clkbuf_8",
        "gf180mcu_fd_sc_mcu7t5v0__clkbuf_4",
        "gf180mcu_fd_sc_mcu7t5v0__clkbuf_2",
    ),
    antenna_diode="gf180mcu_fd_sc_mcu7t5v0__antenna",
    fill_cells=("gf180mcu_fd_sc_mcu7t5v0__fillcap_*", "gf180mcu_fd_sc_mcu7t5v0__fill_*"),
    extraction_rules=(
        "$PDK_ROOT/gf180mcuD/libs.tech/librelane/rules.openrcx.gf180mcuD.nom",
        "$PDK_ROOT/gf180mcuD/libs.tech/openlane/rules.openrcx.gf180mcuD.nom",
    ),
    end_cap="gf180mcu_fd_sc_mcu7t5v0__endcap",
    well_tap="gf180mcu_fd_sc_mcu7t5v0__filltie",
    well_tap_distance_um=20.0,
    tracks=(
        RoutingTracks("Metal1", 0.28, 0.56),
        RoutingTracks("Metal2", 0.28, 0.56),
        RoutingTracks("Metal3", 0.28, 0.56),
        RoutingTracks("Metal4", 0.28, 0.56),
        RoutingTracks("Metal5", 0.45, 0.9),
    ),
    wires=(
        WireProperties("Metal2", 0.225636, 0.135357),
        WireProperties("Metal3", 0.225636, 0.146141),
        WireProperties("Metal4", 0.225637, 0.150688),
        WireProperties("Metal5", 0.0585545, 0.155595),
    ),
    cell_masks=(
        "$PDK_ROOT/gf180mcuD/libs.ref/gf180mcu_fd_sc_mcu7t5v0/gds/gf180mcu_fd_sc_mcu7t5v0.gds"
    ),
    layer_map="$PDK_ROOT/gf180mcuD/libs.tech/klayout/tech/gf180mcu.map",
    rule_deck=RuleDeck(
        script="$PDK_ROOT/gf180mcuD/libs.tech/klayout/tech/drc/gf180mcu.drc",
        settings=(("variant", "gf180mcuD"), ("run_mode", "deep"), ("decks", "all,-density")),
        expected_rules=(
            "NW.1a_LV",
            "PL.1_LV",
            "CO.1",
            "M1.1",
            "V4.1",
            "MT.1",
            "ANT.1",
            "metal1_OFFGRID",
        ),
        left_out="how much of the chip poly, active area and each metal cover",
        top_setting="topcell",
    ),
    comparison_deck=ComparisonDeck(
        script="$PDK_ROOT/gf180mcuD/libs.tech/klayout/tech/lvs/gf180mcu.lvs",
        cell_circuits=(
            "$PDK_ROOT/gf180mcuD/libs.ref/gf180mcu_fd_sc_mcu7t5v0/spice/"
            "gf180mcu_fd_sc_mcu7t5v0.spice"
        ),
        devices=(
            CircuitDevice("nfet_05v0", "M", "nfet_05v0", (("W", "W", 1.0), ("L", "L", 1.0))),
            CircuitDevice("pfet_05v0", "M", "pfet_05v0", (("W", "W", 1.0), ("L", "L", 1.0))),
            *(
                CircuitDevice(
                    model, "D", model, (("AREA", "A", 1.0), ("PJ", "P", 1.0), ("M", "M", 1.0))
                )
                for model in ("diode_nd2ps_06v0", "diode_pd2nw_06v0")
            ),
        ),
        settings=(
            ("run_mode", "deep"),
            ("metal_level", "5LM"),
            ("metal_top", "11K"),
            ("purge", "true"),
        ),
        left_out="nothing that the netlist states",
    ),
)
