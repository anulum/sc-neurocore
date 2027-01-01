# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestMuMax3ScriptGenerator from former test_spintronic_mapper.py

"""Focused suite: TestMuMax3ScriptGenerator from former test_spintronic_mapper.py."""

from __future__ import annotations

import re

import pytest

from sc_neurocore.spintronic.spintronic_mapper import (
    MuMax3ScriptGenerator,
    SpintronicDeviceConfig,
    SpintronicTech,
)


class TestMuMax3ScriptGenerator:
    """Generating MuMax3 simulation scripts."""

    def test_switching_script(self) -> None:
        """The switching script sets the material and runs."""
        dev = SpintronicDeviceConfig.from_tech(SpintronicTech.SOT_MRAM)
        script = MuMax3ScriptGenerator.generate_switching(dev)
        assert "Msat" in script
        assert "Aex" in script
        assert "Run(" in script

    def test_skyrmion_script(self) -> None:
        """The skyrmion script places a skyrmion, relaxes and sets DMI."""
        dev = SpintronicDeviceConfig.from_tech(SpintronicTech.SKYRMION)
        script = MuMax3ScriptGenerator.generate_skyrmion(dev)
        assert "Skyrmion" in script
        assert "Relax" in script
        assert "Dind" in script

    def test_the_current_acts_as_the_technology_needs(self) -> None:
        """Junctions take spins from a fixed layer, walls and skyrmions are pushed."""
        wanted = {
            SpintronicTech.STT_MTJ: ("uniform", "FixedLayer = vector(0, 0, -1)", "vector(0, 0, 2"),
            SpintronicTech.SOT_MRAM: ("uniform", "FixedLayer = vector(0, 1, 0)", "vector(0, 0, 2"),
            SpintronicTech.DOMAIN_WALL: ("TwoDomain", "xi = 0.05", "J = vector(2.00e+12, 0, 0)"),
            SpintronicTech.SKYRMION: ("NeelSkyrmion", "xi = 0.05", "J = vector(2.00e+12, 0, 0)"),
        }
        for tech, parts in wanted.items():
            device = SpintronicDeviceConfig.from_tech(tech)
            script = MuMax3ScriptGenerator.generate_switching(device, 2e12, spin_hall_angle=0.25)
            assert all(part in script for part in parts), script
            assert ("Pol = 0.25" in script) == (tech is SpintronicTech.SOT_MRAM)
            # The film relaxes without excitation; the table starts before the run.
            order = [script.index(key) for key in ("Relax()", "Temp", "J =", "TableAuto", "Run(")]
            assert order == sorted(order)

    def test_the_grid_covers_the_device(self) -> None:
        """Cells times their number are the length and the width."""
        device = SpintronicDeviceConfig(width_nm=33.0, length_nm=77.0)
        for script, length in (
            (MuMax3ScriptGenerator.generate_switching(device), 77.0),
            (MuMax3ScriptGenerator.generate_skyrmion(device), 33.0),
        ):
            counts = re.search(r"SetGridSize\((\d+), (\d+), 1\)", script)
            sizes = re.search(r"SetCellSize\(([\d.]+)e-9, ([\d.]+)e-9, 1.2e-9\)", script)
            assert counts and sizes
            covered = [int(n) * float(x) for n, x in zip(counts.groups(), sizes.groups())]
            assert covered == pytest.approx([length, 33.0], rel=1e-5)
        assert "Temp" not in MuMax3ScriptGenerator.generate_skyrmion(device)
