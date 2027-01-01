# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestCrosstalkAnalyzer from former test_photonic_noc.py

"""Focused suite: TestCrosstalkAnalyzer from former test_photonic_noc.py."""

from __future__ import annotations

import json
import math

import pytest

from sc_neurocore.bridges.photonic_noc import (
    CrosstalkAnalyzer,
    PhotonicCircuitDesign,
    WDMChannel,
)


class TestCrosstalkAnalyzer:
    """WDM crosstalk tests."""

    def test_analyze(self, simple_design: PhotonicCircuitDesign) -> None:
        """Four channels give a negative worst crosstalk."""
        ct = CrosstalkAnalyzer()
        result = ct.analyze(simple_design.wdm_channels)
        assert result["n_channels"] == 4
        assert "worst_xt_db" in result
        assert result["worst_xt_db"] < 0.0

    def test_per_channel_osnr(self, simple_design: PhotonicCircuitDesign) -> None:
        """Each channel reports its OSNR."""
        result = CrosstalkAnalyzer().analyze(simple_design.wdm_channels)
        for ch in result["per_channel"]:
            assert "osnr_db" in ch

    def test_neighbours_add_up_and_a_distant_channel_receives_nothing(self) -> None:
        """Two neighbours give 3 dB more than one, and a channel without one gives None."""
        lines = (1550.0, 1552.0, 1554.0, 1580.0)
        channels = [
            WDMChannel(channel_id=i, wavelength_nm=nm, power_dbm=2.0) for i, nm in enumerate(lines)
        ]

        result = CrosstalkAnalyzer(adjacent_xt_db=-30.0).analyze(channels)

        rows = result["per_channel"]
        assert [row["n_adjacent"] for row in rows] == [1, 2, 1, 0]
        assert rows[0]["crosstalk_db"] == rows[2]["crosstalk_db"] == -30.0
        assert rows[0]["osnr_db"] == 30.0
        assert rows[1]["crosstalk_db"] == pytest.approx(-30.0 + 10.0 * math.log10(2.0))
        assert rows[3]["crosstalk_db"] is None and rows[3]["osnr_db"] is None
        assert result["worst_xt_db"] == rows[1]["crosstalk_db"]

    def test_a_strong_channel_disturbs_a_weak_one(self) -> None:
        """Ten decibels more power at the neighbour leave ten decibels less above it."""
        channels = [
            WDMChannel(channel_id=0, wavelength_nm=1550.0, power_dbm=-5.0),
            WDMChannel(channel_id=1, wavelength_nm=1550.8, power_dbm=5.0),
        ]
        weak, strong = CrosstalkAnalyzer().analyze(channels)["per_channel"]
        assert (weak["crosstalk_db"], weak["osnr_db"]) == pytest.approx((-15.0, 15.0))
        assert (strong["crosstalk_db"], strong["osnr_db"]) == pytest.approx((-35.0, 35.0))

    @pytest.mark.parametrize("lines", [(), (1550.0,), (1550.0, 1600.0)])
    def test_without_neighbours_there_is_no_worst_crosstalk(self, lines: tuple[float, ...]) -> None:
        """No channel, one channel and two distant channels have no crosstalk to report."""
        channels = [WDMChannel(channel_id=i, wavelength_nm=nm) for i, nm in enumerate(lines)]

        result = CrosstalkAnalyzer().analyze(channels)

        assert result["n_channels"] == len(lines)
        assert result["worst_xt_db"] is None
        assert json.loads(json.dumps(result, allow_nan=False)) == result
