# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Focused SDC deck generation tests

"""Verify Synopsys Design Constraints generation and clock-port exclusion."""

from __future__ import annotations

import pytest

from sc_neurocore.asic_flow.asic_flow import (
    DesignParams,
    PDKConfig,
    PDKType,
    SCASICOptimisationConfig,
    SDCGenerator,
)


class TestSDCGenerator:
    """Validate clock, reset, IO-delay, fanout, and driving-cell SDC commands."""

    def test_generates_sdc(self) -> None:
        """Generated SDC creates the named primary clock."""
        pdk = PDKConfig.from_pdk_type(PDKType.SKY130)
        design = DesignParams()
        sdc = SDCGenerator.generate(pdk, design)
        assert "create_clock" in sdc
        assert design.clock_name in sdc

    def test_clock_period(self) -> None:
        """Target frequency in megahertz converts to a nanosecond clock period."""
        pdk = PDKConfig.from_pdk_type(PDKType.SKY130)
        design = DesignParams(target_frequency_mhz=100.0)
        sdc = SDCGenerator.generate(pdk, design)
        assert "10.000" in sdc

    def test_the_reset_is_timed_and_no_path_is_cut(self) -> None:
        """The reset has the budget of an input, and no command hides or skips a path."""
        pdk = PDKConfig.from_pdk_type(PDKType.SKY130)
        sdc = SDCGenerator.generate(pdk, DesignParams(reset_name="rst_n"))

        commands = {line.split()[0] for line in sdc.splitlines() if line[:1].isalpha()}
        assert commands == {
            "create_clock",
            "set_clock_uncertainty",
            "set_input_delay",
            "set_output_delay",
            "set_max_transition",
            "set_max_fanout",
            "set_driving_cell",
            "set_load",
        }
        assert "rst_n" not in sdc

    @pytest.mark.parametrize(("active_low", "edge"), [(True, "rise"), (False, "fall")])
    def test_the_window_of_the_reset_follows_the_inputs(self, active_low: bool, edge: str) -> None:
        """Both ends of the window replace the budget of the edge that releases the reset."""
        pdk = PDKConfig.from_pdk_type(PDKType.SKY130)
        design = DesignParams(
            clock_name="ck",
            reset_name="clear",
            reset_active_low=active_low,
            reset_release_ns=(0.25, 3),
        )
        lines = SDCGenerator.generate(pdk, design).splitlines()

        inputs = next(i for i, line in enumerate(lines) if "[all_inputs]" in line)
        earliest = lines.index(f"set_input_delay -min 0.250 -{edge} -clock ck [get_ports clear]")
        latest = lines.index(f"set_input_delay -max 3.000 -{edge} -clock ck [get_ports clear]")
        assert inputs < earliest < latest

    @pytest.mark.parametrize(
        "window", [(2.0, 1.0), (float("nan"), 1.0), (0.0, float("inf")), (float("-inf"), 0.0)]
    )
    def test_a_window_that_is_none_is_refused(self, window: tuple[float, float]) -> None:
        """Two times that descend or are not finite raise an error that states them."""
        pdk = PDKConfig.from_pdk_type(PDKType.SKY130)
        with pytest.raises(ValueError, match="two ascending finite times, got"):
            SDCGenerator.generate(pdk, DesignParams(reset_release_ns=window))

    def test_sc_fanout_constraint(self) -> None:
        """Stochastic-computing maximum fanout propagates to current_design."""
        pdk = PDKConfig.from_pdk_type(PDKType.SKY130)
        design = DesignParams(sc_optimisation=SCASICOptimisationConfig(max_fanout=8))
        sdc = SDCGenerator.generate(pdk, design)
        assert "set_max_fanout 8" in sdc

    def test_input_delay_and_driving_cell_exclude_clock_port(self) -> None:
        """Input-delay and driving-cell constraints exclude the clock port."""
        pdk = PDKConfig.from_pdk_type(PDKType.SKY130)
        design = DesignParams(clock_name="sys_clk", target_frequency_mhz=100.0)
        sdc = SDCGenerator.generate(pdk, design)
        non_clock_expr = "[delete_from_list [all_inputs] [get_ports sys_clk]]"

        assert f"set_input_delay 2.500 -clock sys_clk {non_clock_expr}" in sdc
        assert f"set_driving_cell -lib_cell sky130_fd_sc_hd__buf_2 {non_clock_expr}" in sdc
        for line in sdc.splitlines():
            stripped = line.strip()
            if stripped.startswith(("set_input_delay", "set_driving_cell")):
                assert not stripped.endswith("[all_inputs]")
