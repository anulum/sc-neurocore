# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestHomeostaticPlasticity from former test_learning_advanced.py

"""Focused suite: TestHomeostaticPlasticity from former test_learning_advanced.py."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pytest
from sc_neurocore.learning.advanced import (
    HomeostaticPlasticity,
)


class TestHomeostaticPlasticity:
    """Homeostatic plasticity."""

    def test_rejects_invalid_parameters_and_initialises_last_scale(self) -> None:
        """Invalid rate/tau fail closed and _last_scale starts as None."""
        controller = HomeostaticPlasticity(target_rate=10.0, tau=5.0)
        assert controller._last_scale is None
        with pytest.raises(ValueError, match="target_rate"):
            HomeostaticPlasticity(target_rate=0.0)
        with pytest.raises(ValueError, match="tau"):
            HomeostaticPlasticity(tau=0.0)
        with pytest.raises(TypeError, match="tau"):
            HomeostaticPlasticity(tau=cast(Any, True))

    def test_active_population_rescales_incoming_projection_weights(self) -> None:
        """An over-active population pulls its weights down and ignores non-data projections."""

        class _Projection:
            def __init__(self) -> None:
                self.data = np.ones(4, dtype=np.float64)

        class _MetadataOnlyProjection:
            pass

        class _Population:
            def __init__(self, projection: _Projection) -> None:
                self.voltages = np.array([1.0, 1.0, 1.0, 0.0])  # 750 Hz
                self._projections: list[Any] = [projection, _MetadataOnlyProjection()]

        proj = _Projection()
        controller = HomeostaticPlasticity(target_rate=10.0, tau=1.0)
        population = _Population(proj)

        controller.update(population)

        assert controller._rate_estimate is not None
        assert controller._rate_estimate == 750.0
        assert np.allclose(proj.data, 0.9)
        assert controller._last_scale == 0.9

        # Second step under silence keeps rate estimate strictly positive via exponential smoothing.
        population.voltages = np.zeros(4, dtype=np.float64)
        controller_short = HomeostaticPlasticity(target_rate=500.0, tau=0.25)
        controller_short.update(type("_P", (), {"voltages": np.ones(4)})())
        controller_short.update(population)
        assert controller_short._rate_estimate is not None
        assert controller_short._rate_estimate > 0.0
        assert controller_short._last_scale == 1.1

    def test_empty_or_nonfinite_voltages_handled_safely(self) -> None:
        """Empty voltage vectors are a no-op and non-finite voltages raise ValueError."""
        controller = HomeostaticPlasticity(target_rate=10.0, tau=10.0)
        controller.update(type("_EmptyPop", (), {"voltages": np.array([])})())
        assert controller._rate_estimate is None
        assert controller._last_scale is None

        with pytest.raises(ValueError, match="finite"):
            controller.update(type("_BadPop", (), {"voltages": np.array([np.nan])})())
