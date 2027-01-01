# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestMultiHarvestAnalysis from former test_sustainability_profiler.py

"""Focused suite: TestMultiHarvestAnalysis from former test_sustainability_profiler.py."""

from __future__ import annotations

import pytest

from sc_neurocore.energy_accounting.sustainability_profiler import (
    analyze_multi_harvest,
    EnergyHarvester,
    FPGAResourceReport,
    HarvestProfile,
    MultiHarvestStack,
)


class TestMultiHarvestAnalysis:
    """Net-zero analysis with stacked harvesters."""

    def test_stacked_net_zero(self) -> None:
        """Enough stacked harvest reaches net zero."""
        fpga = FPGAResourceReport(luts=10, static_power_mw=0.01)
        stack = MultiHarvestStack(
            [
                HarvestProfile(harvester=EnergyHarvester.SOLAR, peak_power_mw=1000, duty_cycle=1.0),
                HarvestProfile(harvester=EnergyHarvester.PIEZO, peak_power_mw=10, duty_cycle=1.0),
            ]
        )
        report = analyze_multi_harvest(fpga, stack)
        assert report.net_zero_feasible
        assert report.time_to_neutral_hours == 0.0

    def test_stacked_deficit(self) -> None:
        """Too little stacked harvest leaves a deficit."""
        fpga = FPGAResourceReport(luts=100000, static_power_mw=500)
        stack = MultiHarvestStack(
            [
                HarvestProfile(harvester=EnergyHarvester.PIEZO),
                HarvestProfile(harvester=EnergyHarvester.RF),
            ]
        )
        report = analyze_multi_harvest(fpga, stack)
        assert not report.net_zero_feasible
        assert report.deficit_mw > 0
        assert report.time_to_neutral_hours * report.harvest_power_mw == pytest.approx(
            report.deficit_mw * 8760.0
        )
