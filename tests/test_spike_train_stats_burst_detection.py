# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestBurstDetection from former test_spike_train_stats.py

"""Focused suite: TestBurstDetection from former test_spike_train_stats.py."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.analysis.spike_stats import (
    burst_detection,
)


class TestBurstDetection:
    """Burst detection by maximum ISI and minimum spike count."""

    def test_detects_burst(self) -> None:
        """Six consecutive spikes form at least one burst of three or more spikes."""
        train = np.zeros(1000, dtype=np.uint8)
        train[100:106] = 1
        bursts = burst_detection(train, dt=0.001, max_isi_ms=2.0, min_spikes=3)
        assert len(bursts) >= 1
        assert bursts[0][2] >= 3

    def test_no_burst_in_regular(self) -> None:
        """A train spiking every 50 ms has no bursts."""
        train = np.zeros(1000, dtype=np.uint8)
        train[::50] = 1
        bursts = burst_detection(train, dt=0.001, max_isi_ms=5.0, min_spikes=3)
        assert len(bursts) == 0

    def test_too_few_spikes_give_no_burst(self) -> None:
        """A train with fewer spikes than ``min_spikes`` has no burst, however short its intervals."""
        train = np.zeros(100, dtype=np.uint8)
        train[10:12] = 1
        assert burst_detection(train, dt=0.001, max_isi_ms=5.0, min_spikes=3) == []

    @pytest.mark.parametrize("dt", [0.001, 1e-4])
    @pytest.mark.parametrize("limit", [3, 7, 10, 11])
    def test_an_interval_of_the_limit_is_in_no_burst(self, limit: int, dt: float) -> None:
        """Intervals as long as the limit make no burst at any time; one step less makes one."""
        at_limit, below = np.zeros((2, 990), dtype=np.uint8)
        at_limit[::limit] = 1
        below[:: limit - 1] = 1
        limit_ms = limit * dt * 1000.0
        assert burst_detection(at_limit, dt=dt, max_isi_ms=limit_ms) == []
        assert [burst[2] for burst in burst_detection(below, dt=dt, max_isi_ms=limit_ms)] == [
            below.sum()
        ]

    def test_a_run_of_too_few_spikes_is_no_burst(self) -> None:
        """Two pairs of spikes are left out, and the run of three between them is found."""
        train = np.zeros(200, dtype=np.uint8)
        train[[10, 12, 90, 92, 94, 170, 172]] = 1
        ((start, end, spikes),) = burst_detection(train, max_isi_ms=5.0, min_spikes=3)
        assert (start, end) == pytest.approx((0.090, 0.094))
        assert spikes == 3
