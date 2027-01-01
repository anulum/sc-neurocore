# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestPowerBreakdown from former test_spintronic_mapper.py

"""Focused suite: TestPowerBreakdown from former test_spintronic_mapper.py."""

from __future__ import annotations

import pytest

from sc_neurocore.spintronic.spintronic_mapper import (
    SpintronicArray,
    SpintronicTech,
    VariabilityModel,
)


class TestPowerBreakdown:
    """The switching and leakage energy breakdown."""

    def test_power_breakdown_keys(self) -> None:
        """The breakdown names switching, leakage and total energy."""
        arr = SpintronicArray(2, 2)
        pb = arr.power_breakdown(bitstream_length=128)
        assert "switching_fj" in pb
        assert "leakage_fj" in pb
        assert "total_fj" in pb

    def test_total_equals_sum(self) -> None:
        """The total is the switching plus the leakage energy."""
        arr = SpintronicArray(4, 4)
        pb = arr.power_breakdown(256)
        assert abs(pb["total_fj"] - pb["switching_fj"] - pb["leakage_fj"]) < 1e-6

    def test_longer_bitstream_more_energy(self) -> None:
        """A longer bitstream costs more total energy."""
        arr = SpintronicArray(4, 4)
        pb_short = arr.power_breakdown(128)
        pb_long = arr.power_breakdown(512)
        assert pb_long["total_fj"] > pb_short["total_fj"]

    def test_energy_positive(self) -> None:
        """Switching and leakage energy are both positive."""
        arr = SpintronicArray(2, 2)
        pb = arr.power_breakdown(256)
        assert pb["switching_fj"] > 0
        assert pb["leakage_fj"] > 0

    def test_the_read_bias_costs_its_square_over_the_resistance(self) -> None:
        """100 mV on 5000 ohm for 1 ns are 2 attojoules."""
        exact = VariabilityModel(width_sigma_pct=0.0, length_sigma_pct=0.0)
        array = SpintronicArray(1, 1, SpintronicTech.STT_MTJ, exact)
        array.cells[0][0].device.parallel_resistance_ohm = 5000.0
        assert array.power_breakdown(1)["leakage_fj"] == pytest.approx(2.0)
