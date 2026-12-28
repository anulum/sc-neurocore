# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestPlanckGrid from former test_zero_coverage_a.py

"""Focused suite: TestPlanckGrid from former test_zero_coverage_a.py."""

from __future__ import annotations

import pytest


class TestPlanckGrid:
    """The Planck-scale grid research module."""

    def test_bekenstein(self) -> None:
        """The bound is the published 2.5769082e43 bits for each kilogram and metre of radius."""
        from eschaton.computronium import PlanckGrid

        ball = PlanckGrid(volume_cm3=4.18879020478639e6, mass_kg=2.0)  # radius of one metre
        assert ball.bekenstein_bound() == pytest.approx(2 * 2.5769082e43, rel=1e-7)

    def test_bremermann(self) -> None:
        """The limit is the published 1.3563925e50 bits per second for each kilogram."""
        from eschaton.computronium import PlanckGrid

        assert PlanckGrid(mass_kg=2.0).bremermann_limit() == pytest.approx(2 * 1.3563925e50)

    def test_simulate_step(self) -> None:
        """The text names both limits of one kilogram in a cubic centimetre."""
        from eschaton.computronium import PlanckGrid

        assert PlanckGrid().simulate_step() == "Capacity: 1.60e+41 bits, Speed: 1.36e+50 ops/s"
