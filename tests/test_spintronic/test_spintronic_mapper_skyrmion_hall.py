# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestSkyrmionHall from former test_spintronic_mapper.py

"""Focused suite: TestSkyrmionHall from former test_spintronic_mapper.py."""

from __future__ import annotations

import math

import pytest

from sc_neurocore.spintronic.spintronic_mapper import (
    MaterialParams,
    SkyrmionHallCorrector,
)


class TestSkyrmionHall:
    """Correcting the skyrmion Hall drift."""

    def test_hall_angle(self) -> None:
        """The skyrmion Hall angle is positive."""
        shc = SkyrmionHallCorrector()
        assert shc.hall_angle_deg > 0

    def test_corrected_position(self) -> None:
        """Correction keeps x and clamps y to the track width."""
        shc = SkyrmionHallCorrector()
        x, y = shc.corrected_position(100.0, 50.0)
        assert x == 100.0
        assert abs(y) <= 25.0  # clamped to track width

    def test_needs_confinement(self) -> None:
        """The confinement flag is a boolean; its value is not checked."""
        shc = SkyrmionHallCorrector()
        assert isinstance(shc.needs_confinement, bool)

    def test_the_angle_follows_the_thiele_equation(self) -> None:
        """Profile and angle of the Pt/Co film, worked out by hand."""
        corrector = SkyrmionHallCorrector.from_material(MaterialParams.pt_co_multilayer())
        assert corrector == SkyrmionHallCorrector()
        assert corrector.wall_width_nm == pytest.approx(4.5815, abs=1e-3)
        assert corrector.radius_nm == pytest.approx(11.439, abs=1e-3)
        shape = corrector.radius_nm / corrector.wall_width_nm
        tangent = 2.0 / (0.015 * (shape + 1.0 / shape))
        assert math.tan(math.radians(corrector.hall_angle_deg)) == pytest.approx(tangent)

    def test_damping_and_size_reduce_the_drift(self) -> None:
        """A strongly damped or a large skyrmion follows the current better."""
        angles = [SkyrmionHallCorrector(damping_alpha=a).hall_angle_deg for a in (0.01, 0.1, 1.0)]
        assert angles == sorted(angles, reverse=True)
        assert SkyrmionHallCorrector(dmi_strength=3.8e-3).hall_angle_deg < angles[0]
        assert SkyrmionHallCorrector(topological_charge=0).hall_angle_deg == 0.0

    def test_the_charge_gives_the_side(self) -> None:
        """Opposite charges drift to opposite sides."""
        left = SkyrmionHallCorrector(topological_charge=-1, damping_alpha=0.9)
        right = SkyrmionHallCorrector(topological_charge=1, damping_alpha=0.9)
        assert left.corrected_position(10.0, 50.0)[1] == -right.corrected_position(10.0, 50.0)[1]
        assert 0.0 < right.corrected_position(10.0, 50.0)[1] < 25.0

    @pytest.mark.parametrize("strength", [0.0, 3.9e-3, math.nan])
    def test_films_without_a_single_skyrmion_are_refused(self, strength: float) -> None:
        """Too little or too much DMI leaves no stable radius."""
        with pytest.raises(ValueError, match="between 0 and 0.00382"):
            SkyrmionHallCorrector(dmi_strength=strength)

    def test_a_film_without_damping_is_refused(self) -> None:
        """The drift angle needs a positive damping."""
        with pytest.raises(ValueError, match="must be positive"):
            SkyrmionHallCorrector(damping_alpha=0.0)
