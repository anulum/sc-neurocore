# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestSCAbsorbEncoder from former test_memristor_mapper.py

"""Focused suite: TestSCAbsorbEncoder from former test_memristor_mapper.py."""

from __future__ import annotations

import numpy as np
import pytest
from sc_neurocore.memristor.memristor_mapper import (
    ConductanceModel,
    MemristorTechnology,
    SCAbsorbEncoder,
    VariabilityInjector,
)


class TestSCAbsorbEncoder:
    """Stochastic encoding that absorbs device deviation."""

    def test_adjusted_thresholds_shape(self) -> None:
        """Adjusted thresholds have the array's shape."""
        m = ConductanceModel(MemristorTechnology.GENERIC)
        inj = VariabilityInjector(m, seed=42)
        w = np.random.default_rng(0).random((4, 4))
        _, g = inj.inject_full(w)
        thresholds = SCAbsorbEncoder.compute_adjusted_thresholds(w, g, m)
        assert thresholds.shape == (4, 4)

    def test_ideal_gives_256(self) -> None:
        """Ideal devices keep the nominal threshold of 256."""
        m = ConductanceModel(MemristorTechnology.GENERIC)
        w = np.ones((2, 2)) * 0.5
        g_ideal = np.array([[m.target_conductance(int(round(0.5 * (m.num_levels - 1))))] * 2] * 2)
        thresholds = SCAbsorbEncoder.compute_adjusted_thresholds(w, g_ideal, m)
        assert np.all(thresholds == 256)

    def test_deviated_compensates(self) -> None:
        """Deviated devices raise their thresholds."""
        m = ConductanceModel(MemristorTechnology.GENERIC)
        w = np.ones((2, 2)) * 0.5
        g_deviated = (
            np.ones((2, 2)) * m.target_conductance(int(round(0.5 * (m.num_levels - 1)))) * 0.8
        )
        thresholds = SCAbsorbEncoder.compute_adjusted_thresholds(w, g_deviated, m)
        assert np.all(thresholds > 256)

    @pytest.mark.parametrize("conductance", [1e-7, 1e-10, 1e-12, 2e-15])
    def test_a_device_that_hardly_conducts_gets_the_largest_threshold(
        self, conductance: float
    ) -> None:
        """The threshold stays at its bound, however far the device is off."""
        m = ConductanceModel(MemristorTechnology.GENERIC)
        thresholds = SCAbsorbEncoder.compute_adjusted_thresholds(
            np.ones((1, 1)), np.array([[conductance]]), m
        )
        assert thresholds.tolist() == [[65535]]

    @pytest.mark.parametrize(
        ("weight", "conductance", "named"),
        [(np.nan, 1e-4, "weights"), (0.5, np.nan, "conductances")],
    )
    def test_what_is_no_number_is_refused(
        self, weight: float, conductance: float, named: str
    ) -> None:
        """No threshold is made up for a weight or a measurement that is missing."""
        m = ConductanceModel(MemristorTechnology.GENERIC)
        with pytest.raises(ValueError, match=f"{named} must not be NaN"):
            SCAbsorbEncoder.compute_adjusted_thresholds(
                np.array([[weight]]), np.array([[conductance]]), m
            )
