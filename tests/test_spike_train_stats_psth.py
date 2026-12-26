# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestPSTH from former test_spike_train_stats.py

"""Focused suite: TestPSTH from former test_spike_train_stats.py."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.analysis.spike_stats import (
    psth,
)
from tests.spike_train_stats_support import (
    _poisson_train,
)


class TestPSTH:
    """The peri-stimulus time histogram."""

    def test_shape(self) -> None:
        """Ten trials give a non-empty PSTH with one rate per bin centre."""
        trials = [_poisson_train(100.0, 0.5, seed=i) for i in range(10)]
        rates, centers = psth(trials, bin_ms=10.0)
        assert rates.size > 0
        assert rates.size == centers.size

    def test_empty(self) -> None:
        """No trials give an empty PSTH."""
        rates, centers = psth([])
        assert rates.size == 0

    @pytest.mark.parametrize(
        ("bin_ms", "dt", "bin_steps"),
        [(5.0, 1e-3, 5), (2.5, 1e-3, 2), (0.2, 1e-3, 1), (0.3, 1e-4, 3), (0.7, 1e-4, 7)],
    )
    def test_a_spike_in_each_step_has_the_rate_of_the_steps(
        self, bin_ms: float, dt: float, bin_steps: int
    ) -> None:
        """The rates and the centres follow the width that the whole steps in a bin have."""
        rates, centers = psth([np.ones(42, dtype=np.int8)], bin_ms=bin_ms, dt=dt)
        assert rates == pytest.approx(np.full(42 // bin_steps, 1 / dt))
        width = bin_steps * dt * 1000
        assert centers == pytest.approx((np.arange(42 // bin_steps) + 0.5) * width)

    def test_a_trial_counts_as_far_as_it_lasts(self) -> None:
        """A bin that a trial does not fill holds the mean of the trials that do."""
        trials = [np.ones(20), np.zeros(12), np.zeros(0)]
        rates, centers = psth(trials, bin_ms=5.0)
        assert rates == pytest.approx([500.0, 500.0, 1000.0, 1000.0])
        assert centers == pytest.approx([2.5, 7.5, 12.5, 17.5])

    def test_trials_shorter_than_a_bin_give_no_bin(self) -> None:
        """Nine steps do not fill a bin of ten."""
        rates, centers = psth([np.ones(9), np.ones(3)], bin_ms=10.0)
        assert (rates.size, centers.size) == (0, 0)
