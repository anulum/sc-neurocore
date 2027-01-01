# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — ASIC design and stochastic-computing synthesis parameters

"""Define physical and stochastic-computing parameters for ASIC decks."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from sc_neurocore._script_text import script_path, script_word


@dataclass(frozen=True)
class SCASICOptimisationConfig:
    """SC-specific synthesis settings for stochastic neuromorphic datapaths."""

    share_stochastic_counters: bool = True
    reduce_constant_widths: bool = True
    preserve_lfsr_hierarchy: bool = True
    max_fanout: int = 16
    abc_delay_margin: float = 0.90

    def yosys_passes(self) -> List[str]:
        """Return the ordered Yosys passes selected for the SC datapath."""
        passes: List[str] = []
        if self.reduce_constant_widths:
            passes.append("wreduce")
        if self.share_stochastic_counters:
            passes.extend(["share", "opt_share"])
        passes.append("opt_clean -purge")
        return passes


@dataclass
class DesignParams:
    """ASIC design parameters.

    The corners of the die and of the core decide the floor plan. ``aspect_ratio`` and
    ``io_margin_um`` are demands on them: a floor plan that misses a stated one is refused.

    Attributes
    ----------
    top_module : str, default="sc_neurocore_top"
        Name of the top module.
    clock_name : str, default="clk"
        Port of the clock.
    reset_name : str, default="rst_n"
        Port of the reset.
    reset_active_low : bool, default=True
        Level of the active reset. An active-low reset is released by its rising edge, an
        active-high one by its falling edge, and ``reset_release_ns`` times that edge.
    target_frequency_mhz : float, default=100.0
        Frequency of the clock.
    die_area_um : Tuple[float, float, float, float], default=(0, 0, 500, 500)
        Left, lower, right and upper edge of the die.
    core_area_um : Tuple[float, float, float, float], default=(20, 20, 480, 480)
        The same edges of the area for the cells.
    utilisation : float, default=0.5
        Density of the placement.
    aspect_ratio : Optional[float], default=None
        Height of the core over its width, which the core must have within one percent.
    io_margin_um : Optional[float], default=None
        Room that the core must leave to each edge of the die.
    power_nets : List[str], default=field(default_factory=lambda: ["VDD", "VSS"])
        The supply net and the ground net.
    rtl_files : List[str], default=field(default_factory=list)
        Sources of the design.
    sc_optimisation : SCASICOptimisationConfig, default=field(default_factory=SCASICOptimisationConfig)
        Settings of the synthesis.
    reset_release_ns : Optional[Tuple[float, float]], default=None
        Earliest and latest time in nanoseconds after a clock edge at which the reset is
        released; without it the reset has the budget of every other input.
    hold_uncertainty_ns : float, default=0.25
        Time in nanoseconds that hold checks keep in reserve for the spread of the clock. The
        default is the value that open_pdks states for GF180MCU.
    """

    top_module: str = "sc_neurocore_top"
    clock_name: str = "clk"
    reset_name: str = "rst_n"
    reset_active_low: bool = True
    target_frequency_mhz: float = 100.0
    die_area_um: Tuple[float, float, float, float] = (0, 0, 500, 500)
    core_area_um: Tuple[float, float, float, float] = (20, 20, 480, 480)
    utilisation: float = 0.5
    aspect_ratio: Optional[float] = None
    io_margin_um: Optional[float] = None
    power_nets: List[str] = field(default_factory=lambda: ["VDD", "VSS"])
    rtl_files: List[str] = field(default_factory=list)
    sc_optimisation: SCASICOptimisationConfig = field(default_factory=SCASICOptimisationConfig)
    reset_release_ns: Optional[Tuple[float, float]] = None
    hold_uncertainty_ns: float = 0.25

    def __post_init__(self) -> None:
        """Check the texts of a new design as :meth:`check_texts` does."""
        self.check_texts()

    def check_texts(self) -> None:
        """Refuse names and paths that could add a command to a script of the flow.

        The name of the top module, the clock, the reset and every supply net and the path of
        every RTL file is one plain word for Tcl, Make and a shell. Any other text raises
        ``ScriptTextRefused``, a ``ValueError``. Each generator asks again, because the fields
        of a design can change after it was made.
        """
        script_word(self.top_module, "top module name")
        script_word(self.clock_name, "clock name")
        script_word(self.reset_name, "reset name")
        for net in self.power_nets:
            script_word(net, "supply net")
        for path in self.rtl_files:
            script_path(path, "RTL file")

    def check_floor_plan(self) -> None:
        """Refuse corners that miss the stated shape of the core or its room to the die.

        Raises
        ------
        ValueError
            The core has no area, its shape differs from ``aspect_ratio`` by more than one
            percent, or it comes nearer to an edge of the die than ``io_margin_um``.
        """
        left, lower, right, upper = self.core_area_um
        width, height = right - left, upper - lower
        if not (width > 0 and height > 0):
            raise ValueError(f"the core {self.core_area_um} has no area")
        if self.aspect_ratio is not None:
            ratio = height / width
            if not math.isclose(ratio, self.aspect_ratio, rel_tol=0.01):
                raise ValueError(
                    f"the core is {width:g} um wide and {height:g} um high, a ratio of {ratio:.3g};"
                    f" aspect_ratio asks for {self.aspect_ratio:g}"
                )
        if self.io_margin_um is not None:
            die = self.die_area_um
            room = min(left - die[0], lower - die[1], die[2] - right, die[3] - upper)
            if not room >= self.io_margin_um:
                raise ValueError(
                    f"the core leaves {room:g} um to the nearest edge of the die;"
                    f" io_margin_um asks for {self.io_margin_um:g}"
                )

    @property
    def clock_period_ns(self) -> float:
        """Return the target clock period in nanoseconds."""
        return 1000.0 / self.target_frequency_mhz

    @property
    def die_width_um(self) -> float:
        """Return the die width in micrometres."""
        return self.die_area_um[2] - self.die_area_um[0]

    @property
    def die_height_um(self) -> float:
        """Return the die height in micrometres."""
        return self.die_area_um[3] - self.die_area_um[1]

    @property
    def core_area_mm2(self) -> float:
        """Return the rectangular core area in square millimetres."""
        w = self.core_area_um[2] - self.core_area_um[0]
        h = self.core_area_um[3] - self.core_area_um[1]
        return (w * h) / 1e6
