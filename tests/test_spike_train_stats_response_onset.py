# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestResponseOnset from former test_spike_train_stats.py

"""Focused suite: TestResponseOnset from former test_spike_train_stats.py."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.analysis.spike_stats import (
    response_onset,
)


class TestResponseOnset:
    """Detection of the response onset after a baseline."""

    def test_detects(self) -> None:
        """A burst at step 200 after a 150-step baseline is detected between 0.15 and 0.25 s."""
        train = np.zeros(500, dtype=np.uint8)
        train[200:210] = 1
        onset = response_onset(train, baseline_steps=150)
        assert 0.15 < onset < 0.25

    def test_no_response(self) -> None:
        """A silent train gives NaN."""
        assert np.isnan(response_onset(np.zeros(200, dtype=np.uint8), baseline_steps=100))

    def test_the_spread_of_the_baseline_raises_the_limit(self) -> None:
        """A baseline of 0 and 2 has mean 1 and deviation 1: 4 stays at the limit, 5 exceeds it."""
        counts = np.array([0, 2] * 10 + [4, 4, 5, 9])
        assert response_onset(counts, baseline_steps=20) == pytest.approx(0.022)

    def test_a_spike_at_the_limit_is_no_onset(self) -> None:
        """Ten spikes in a hundred steps put the limit at 0.1 + 3 * 0.3 = 1, wherever they are."""
        rng = np.random.default_rng(5)
        for _ in range(100):
            train = np.zeros(101, dtype=np.int32)
            train[rng.choice(100, 10, replace=False)] = 1
            train[100] = 1
            assert np.isnan(response_onset(train))
