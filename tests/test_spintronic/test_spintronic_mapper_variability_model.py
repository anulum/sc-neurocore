# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestVariabilityModel from former test_spintronic_mapper.py

"""Focused suite: TestVariabilityModel from former test_spintronic_mapper.py."""

from __future__ import annotations

import numpy as np
import pytest
from sc_neurocore.spintronic.spintronic_mapper import (
    SpintronicDeviceConfig,
    SpintronicTech,
    VariabilityModel,
)


class TestVariabilityModel:
    """Process variability applied to a device."""

    def test_apply(self) -> None:
        """Variability changes the width or the length."""
        rng = np.random.default_rng(42)
        base = SpintronicDeviceConfig.from_tech(SpintronicTech.SOT_MRAM)
        var = VariabilityModel()
        varied = var.apply(base, rng)
        assert varied.width_nm != base.width_nm or varied.length_nm != base.length_nm

    def test_apply_clamps(self) -> None:
        """Varied width and damping stay above their floors."""
        rng = np.random.default_rng(42)
        base = SpintronicDeviceConfig.from_tech(SpintronicTech.SOT_MRAM)
        var = VariabilityModel(width_sigma_pct=500)
        varied = var.apply(base, rng)
        assert varied.width_nm >= 10.0
        assert varied.material.damping_alpha >= 0.001

    def test_zero_variability(self) -> None:
        """Zero variability leaves the width unchanged."""
        rng = np.random.default_rng(42)
        var = VariabilityModel(
            width_sigma_pct=0,
            length_sigma_pct=0,
            ku_sigma_pct=0,
            dmi_sigma_pct=0,
            damping_sigma_pct=0,
            ms_sigma_pct=0,
        )
        base = SpintronicDeviceConfig.from_tech(SpintronicTech.SOT_MRAM)
        varied = var.apply(base, rng)
        assert abs(varied.width_nm - base.width_nm) < 1e-6

    def test_resistance_follows_the_area(self) -> None:
        """The product of resistance and area stays the one of the nominal device."""
        base = SpintronicDeviceConfig.from_tech(SpintronicTech.SOT_MRAM)
        varied = VariabilityModel().apply(base, np.random.default_rng(3))
        product = base.parallel_resistance_ohm * base.area_nm2
        assert varied.parallel_resistance_ohm != base.parallel_resistance_ohm
        assert varied.parallel_resistance_ohm * varied.area_nm2 == pytest.approx(product)
