# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestSpintronicMapper from former test_spintronic_mapper.py

"""Focused suite: TestSpintronicMapper from former test_spintronic_mapper.py."""

from __future__ import annotations

import numpy as np
import pytest
from sc_neurocore.spintronic.spintronic_mapper import (
    SpintronicMapper,
    SpintronicTech,
    VariabilityModel,
)


class TestSpintronicMapper:
    """Mapping a network onto a spintronic array."""

    def test_map_network(self) -> None:
        """An 8 by 16 weight matrix maps to an 8 by 16 array."""
        mapper = SpintronicMapper()
        w = np.random.default_rng(42).integers(0, 256, (8, 16), dtype=np.int32)
        arr, result = mapper.map_network(w)
        assert result.array_rows == 8
        assert result.array_cols == 16
        assert result.total_energy_fj > 0

    def test_all_techs(self) -> None:
        """Every technology maps with a positive area."""
        w = np.ones((4, 4), dtype=np.int32) * 128
        for tech in SpintronicTech:
            mapper = SpintronicMapper(tech=tech)
            arr, result = mapper.map_network(w)
            assert result.tech == tech
            assert result.total_area_um2 > 0

    def test_monte_carlo_yield(self) -> None:
        """The Monte Carlo yield lies between 0 and 1."""
        mapper = SpintronicMapper()
        w = np.ones((4, 4), dtype=np.int32) * 128
        yld = mapper.monte_carlo_yield(w, n_trials=50, tolerance_q88=128)
        assert 0.0 <= yld <= 1.0

    def test_yield_high_tolerance(self) -> None:
        """A very high tolerance gives a yield of 1."""
        mapper = SpintronicMapper()
        w = np.ones((4, 4), dtype=np.int32) * 128
        yld = mapper.monte_carlo_yield(w, n_trials=20, tolerance_q88=256)
        assert yld == 1.0  # very high tolerance → 100% yield

    def test_yield_falls_with_variability_and_rises_with_tolerance(self) -> None:
        """Large cells conduct more, so a cell reads a weight that depends on its size."""
        weights = np.full((4, 4), 200, dtype=np.int32)

        def yield_of(sigma_pct: float, tolerance: int) -> float:
            variability = VariabilityModel(width_sigma_pct=sigma_pct, length_sigma_pct=0.0)
            mapper = SpintronicMapper(variability=variability)
            return mapper.monte_carlo_yield(weights, n_trials=400, tolerance_q88=tolerance)

        assert yield_of(0.0, 0) == 1.0
        # Sixteen cells within 2.5 standard deviations of 3 per cent each.
        assert yield_of(3.0, 15) == pytest.approx(0.9876**16, abs=0.07)
        assert yield_of(3.0, 7) < yield_of(3.0, 11) < yield_of(3.0, 15) < yield_of(3.0, 30) == 1.0
        assert yield_of(10.0, 15) < 0.01

    def test_the_error_rate_is_a_probability(self) -> None:
        """A large array stays below one; a small one has the rate of its cells."""
        small = SpintronicMapper().map_network(np.zeros((2, 3), dtype=np.int32))[1]
        assert small.bit_error_rate == pytest.approx(6e-6, rel=1e-5)
        assert small.mc_yield is None
        large = SpintronicMapper().map_network(np.zeros((1000, 1), dtype=np.int32))[1]
        assert large.bit_error_rate == pytest.approx(1 - (1 - 1e-6) ** 1000)
