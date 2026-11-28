# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestHomeostaticPlasticity from former test_advanced_plasticity.py

"""Focused suite: TestHomeostaticPlasticity from former test_advanced_plasticity.py."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
from sc_neurocore.network.projection import Projection
from sc_neurocore.network.population import Population
from sc_neurocore.network.network import Network
from sc_neurocore.learning.advanced import (
    HomeostaticPlasticity,
)


class TestHomeostaticPlasticity:
    """Homeostatic scaling of the projection weights."""

    def test_update_runs(
        self, simple_net: tuple[Network, Population, Population, Projection]
    ) -> None:
        """An update estimates the current firing rate and scales weights directionally."""
        _, pop_a, _, proj = simple_net
        hp = HomeostaticPlasticity(target_rate=10.0, tau=100.0)
        hp.update(pop_a)
        assert hp._rate_estimate is not None
        assert float(hp._rate_estimate) == 0.0

        # Active population above target rate (1000 Hz > 10 Hz) scales weights down by clipped 0.9.
        pop_a.voltages[:] = 1.0
        cast(Any, pop_a)._projections = [proj]
        w_before = proj.data.copy()
        hp_high = HomeostaticPlasticity(target_rate=10.0, tau=100.0)
        hp_high.update(pop_a)
        assert hp_high._rate_estimate == 1000.0
        assert hp_high._last_scale == 0.9
        np.testing.assert_allclose(proj.data, w_before * 0.9)

        # Active population below target rate scales weights up by clipped 1.1.
        pop_a.voltages[:] = 0.0
        pop_a.voltages[0] = 1.0
        w_low_before = proj.data.copy()
        hp_low = HomeostaticPlasticity(target_rate=500.0, tau=100.0)
        hp_low.update(pop_a)
        expected_rate = float(np.mean(pop_a.voltages > 0.9) * 1000.0)
        assert hp_low._rate_estimate == expected_rate
        assert hp_low._last_scale == 1.1
        np.testing.assert_allclose(proj.data, w_low_before * 1.1)
