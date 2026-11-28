# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestShortTermPlasticity from former test_learning_advanced.py

"""Focused suite: TestShortTermPlasticity from former test_learning_advanced.py."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pytest
from sc_neurocore.learning.advanced import (
    ShortTermPlasticity,
)


class TestShortTermPlasticity:
    """Short-term synaptic plasticity."""

    def test_depressing_and_facilitating_dynamics_and_recovery(self) -> None:
        """Tsodyks-Markram STP depresses, facilitates, and recovers under silence."""
        dep = ShortTermPlasticity(tau_d=200.0, tau_f=20.0, u_se=0.5, dt=1.0)
        r_dep = [float(dep.update(np.array([1.0]))[0]) for _ in range(5)]
        assert r_dep[0] > r_dep[1] > r_dep[2] > 0.0
        assert dep._x is not None
        x_depleted = float(dep._x[0])
        for _ in range(250):
            dep.update(np.array([0.0]))
        assert float(dep._x[0]) > x_depleted + 0.3

        fac = ShortTermPlasticity(tau_d=20.0, tau_f=600.0, u_se=0.1, dt=1.0)
        r_fac = [float(fac.update(np.array([1.0]))[0]) for _ in range(3)]
        assert r_fac[1] > r_fac[0] > 0.0

    def test_short_time_constants_stay_unconditionally_bounded_in_unit_interval(
        self,
    ) -> None:
        """Exact exponential integration stays in [0, 1] even when tau < dt."""
        stp = ShortTermPlasticity(tau_d=0.2, tau_f=0.2, u_se=0.5, dt=1.0)
        for step_idx in range(10):
            spikes = np.array([1.0 if step_idx % 2 == 0 else 0.0, 1.0])
            release = stp.update(spikes)
            assert np.all(np.isfinite(release))
            assert np.all((release >= 0.0) & (release <= 1.0))
            assert stp._x is not None and stp._u is not None
            assert np.all((stp._x >= 0.0) & (stp._x <= 1.0))
            assert np.all((stp._u >= stp.u_se - 1e-12) & (stp._u <= 1.0))

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"tau_d": 0.0},
            {"tau_d": -5.0},
            {"tau_d": float("nan")},
            {"tau_d": cast(Any, True)},
            {"tau_f": 0.0},
            {"tau_f": float("inf")},
            {"u_se": 0.0},
            {"u_se": 1.2},
            {"u_se": float("nan")},
            {"dt": 0.0},
            {"dt": -1.0},
        ],
    )
    def test_rejects_invalid_parameters(self, kwargs: dict[str, Any]) -> None:
        """Non-physical STP parameters are refused at construction."""
        with pytest.raises((TypeError, ValueError)):
            ShortTermPlasticity(**kwargs)

    def test_rejects_invalid_or_resized_spike_vectors(self) -> None:
        """Non-1D, empty, non-finite, or resized pre_spikes arrays fail closed."""
        stp = ShortTermPlasticity()
        with pytest.raises(ValueError, match="1D"):
            stp.update(np.ones((2, 2)))
        with pytest.raises(ValueError, match="non-empty"):
            stp.update(np.array([], dtype=np.float64))
        with pytest.raises(ValueError, match="finite"):
            stp.update(np.array([1.0, np.nan]))
        stp.update(np.array([1.0, 0.0]))
        with pytest.raises(ValueError, match="expected length 2"):
            stp.update(np.array([1.0, 0.0, 1.0]))
