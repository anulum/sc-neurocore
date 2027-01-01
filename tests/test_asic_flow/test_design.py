# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — ASIC design parameter tests

"""Exercise ASIC geometry, clocks, and stochastic synthesis settings."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from sc_neurocore._script_text import ScriptTextRefused
from sc_neurocore.asic_flow.asic_flow import (
    DesignParams,
    FloorplanGenerator,
    PDKConfig,
    PDKType,
    SCASICOptimisationConfig,
)


class TestDesignParams:
    """The geometry and the clock follow from the stated numbers, the names are checked."""

    def test_clock_period(self) -> None:
        """The period is the reciprocal of the frequency, in nanoseconds."""
        dp = DesignParams(target_frequency_mhz=100.0)
        assert abs(dp.clock_period_ns - 10.0) < 0.01

    def test_die_dimensions(self) -> None:
        """Width and height come from the corners of the die."""
        dp = DesignParams(die_area_um=(0, 0, 1000, 800))
        assert dp.die_width_um == 1000
        assert dp.die_height_um == 800

    def test_core_area(self) -> None:
        """The core area is stated in square millimetres."""
        dp = DesignParams(core_area_um=(20, 20, 480, 480))
        assert abs(dp.core_area_mm2 - 0.2116) < 0.001

    def test_a_floor_plan_that_meets_its_demands_is_written(self) -> None:
        """The stated shape and room agree with the corners, and 100 by 101 is square enough."""
        pdk = PDKConfig.from_pdk_type(PDKType.SKY130)
        design = DesignParams(
            die_area_um=(0, 0, 120, 131),
            core_area_um=(10, 15, 110, 116),
            aspect_ratio=1.0,
            io_margin_um=10,
        )
        assert "-core_area {10 15 110 116}" in FloorplanGenerator.generate(pdk, design)

    @pytest.mark.parametrize(
        ("demand", "message"),
        [
            ({"aspect_ratio": 2.0}, "a ratio of 1; aspect_ratio asks for 2"),
            ({"io_margin_um": 20.5}, "leaves 20 um to the nearest edge of the die; io_margin_um"),
            ({"core_area_um": (20, 20, 20, 480)}, "has no area"),
        ],
    )
    def test_a_floor_plan_that_misses_a_demand_is_refused(
        self, demand: dict[str, Any], message: str
    ) -> None:
        """The refusal states the corners' own value and the demand."""
        pdk = PDKConfig.from_pdk_type(PDKType.SKY130)
        with pytest.raises(ValueError, match=message):
            FloorplanGenerator.generate(pdk, DesignParams(**demand))

    @pytest.mark.parametrize("bad", ["", "-force", "a b", "a;exec", "$(X)", "[exec id]", "a\nb"])
    @pytest.mark.parametrize(
        "make",
        [
            lambda bad: DesignParams(top_module=bad),
            lambda bad: DesignParams(clock_name=bad),
            lambda bad: DesignParams(reset_name=bad),
            lambda bad: DesignParams(power_nets=["VDD", bad]),
            lambda bad: DesignParams(rtl_files=["top.v", bad]),
        ],
    )
    def test_a_name_or_a_path_that_is_no_single_word_is_refused(
        self, make: Callable[[str], DesignParams], bad: str
    ) -> None:
        """Tcl, Make and a shell would split it, replace a part of it or run it."""
        with pytest.raises(ScriptTextRefused, match="^Invalid "):
            make(bad)

    def test_a_layout_cell_may_have_a_name_that_verilog_reserves(self) -> None:
        """A cell of a layout called ``small`` is no Verilog module."""
        assert DesignParams(top_module="small").top_module == "small"


def test_sc_optimisation_can_disable_optional_yosys_passes() -> None:
    """Disabled width reduction and sharing leave only deterministic cleanup."""
    config = SCASICOptimisationConfig(
        reduce_constant_widths=False,
        share_stochastic_counters=False,
    )

    assert config.yosys_passes() == ["opt_clean -purge"]
