# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestHarvestProfile from former test_sustainability_profiler.py

"""Focused suite: TestHarvestProfile from former test_sustainability_profiler.py."""

from __future__ import annotations

import pytest
from sc_neurocore.energy_accounting.sustainability_profiler import (
    EnergyHarvester,
    HarvestProfile,
)


class TestHarvestProfile:
    """Power profiles of energy harvesters."""

    def test_default_peak_from_type(self) -> None:
        """A harvester type sets its default peak."""
        h = HarvestProfile(harvester=EnergyHarvester.SOLAR)
        assert h.peak_power_mw == 50.0

    def test_average_power(self) -> None:
        """The profile reports its average power."""
        h = HarvestProfile(harvester=EnergyHarvester.PIEZO, duty_cycle=0.5)
        assert h.average_power_mw == 0.25

    def test_solar_night_zero(self) -> None:
        """Solar harvests nothing at night."""
        h = HarvestProfile(harvester=EnergyHarvester.SOLAR)
        assert h.power_at(2.0) == 0.0

    def test_solar_noon_peak(self) -> None:
        """Solar peaks at noon."""
        h = HarvestProfile(harvester=EnergyHarvester.SOLAR)
        noon = h.power_at(12.0)
        assert noon == pytest.approx(h.peak_power_mw)

    @pytest.mark.parametrize("duty_cycle", [0.0, 0.3, 0.5, 1.0])
    def test_solar_mean_is_the_mean_of_its_day(self, duty_cycle: float) -> None:
        """The mean power is that of the curve, for short and long days."""
        h = HarvestProfile(harvester=EnergyHarvester.SOLAR, duty_cycle=duty_cycle)
        steps = 24_000
        mean = sum(h.power_at(24.0 * (k + 0.5) / steps) for k in range(steps)) / steps
        assert h.average_power_mw == pytest.approx(mean, rel=1e-6)

    def test_solar_days_repeat(self) -> None:
        """The second day is like the first one."""
        h = HarvestProfile(harvester=EnergyHarvester.SOLAR)
        assert [h.power_at(24.0 + k) for k in range(24)] == [h.power_at(k) for k in range(24)]
        assert h.power_at(36.0) == pytest.approx(h.peak_power_mw)

    def test_piezo_constant(self) -> None:
        """Piezoelectric harvest is constant through the day."""
        h = HarvestProfile(harvester=EnergyHarvester.PIEZO)
        assert h.power_at(0) == h.power_at(12)

    def test_energy_over_duration(self) -> None:
        """Energy over a duration is average power times time."""
        h = HarvestProfile(harvester=EnergyHarvester.RF)
        energy = h.energy_over(10.0)
        assert energy == pytest.approx(h.average_power_mw * 10.0)
