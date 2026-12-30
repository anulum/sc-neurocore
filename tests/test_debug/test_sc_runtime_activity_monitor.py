# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestActivityMonitor from former test_sc_runtime.py

"""Focused suite: TestActivityMonitor from former test_sc_runtime.py."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from sc_neurocore.control.sc_runtime import (
    ActivityMonitor,
    ActivityZone,
)


class TestActivityMonitor:
    """Monitoring bitstream density and correlation."""

    def test_observe_returns_metrics(self) -> None:
        """An observation reports density, SCC and its average."""
        mon = ActivityMonitor()
        bs = np.ones(100, dtype=np.uint8)
        m = mon.observe(bs)
        assert "density" in m
        assert "scc" in m
        assert "ema_scc" in m
        assert "activity_zone" in m

    def test_density_all_ones(self) -> None:
        """An all-ones stream has density 1."""
        mon = ActivityMonitor()
        m = mon.observe(np.ones(100, dtype=np.uint8))
        assert m["density"] == 1.0

    def test_density_all_zeros(self) -> None:
        """An all-zeros stream has density 0."""
        mon = ActivityMonitor()
        m = mon.observe(np.zeros(100, dtype=np.uint8))
        assert m["density"] == 0.0

    def test_scc_with_reference(self) -> None:
        """A stream compared with itself has an SCC of 1."""
        mon = ActivityMonitor()
        a = np.array([1, 0, 1, 0, 1, 0, 1, 0], dtype=np.uint8)
        b = np.array([1, 0, 1, 0, 1, 0, 1, 0], dtype=np.uint8)
        m = mon.observe(a, reference=b)
        assert m["scc"] == pytest.approx(1.0)

    def test_drift_detection(self) -> None:
        """A sustained correlation is reported as drift."""
        mon = ActivityMonitor(drift_threshold=0.2)
        a = np.array([1, 0, 1, 1, 0, 0, 1, 0], dtype=np.uint8)
        b = a.copy()
        for _ in range(50):
            m = mon.observe(a, reference=b)
        assert m["drift_detected"] is True

    def test_mean_density_accumulates(self) -> None:
        """The mean density averages the observed streams."""
        mon = ActivityMonitor()
        for _ in range(10):
            mon.observe(np.ones(100, dtype=np.uint8))
        assert mon.mean_density == pytest.approx(1.0)

    def test_activity_zone_tracking(self) -> None:
        """An all-zero stream puts the monitor in the idle zone."""
        mon = ActivityMonitor()
        mon.observe(np.zeros(100, dtype=np.uint8))
        assert mon.current_zone == ActivityZone.IDLE

    def test_activity_zone_burst(self) -> None:
        """Saturated streams put the monitor in the burst zone."""
        mon = ActivityMonitor()
        mon.observe(np.ones(100, dtype=np.uint8))
        assert mon.current_zone == ActivityZone.BURST

    def test_scc_of_silent_streams_is_zero(self) -> None:
        """All-zero streams give an SCC of 0."""
        mon = ActivityMonitor()
        m = mon.observe(np.zeros(8, dtype=np.uint8), reference=np.zeros(8, dtype=np.uint8))
        assert m["scc"] == 0.0

    @pytest.mark.parametrize("stream", [np.array([1.5, 0.5]), np.zeros(0)])
    def test_a_refused_comparison_leaves_the_monitor_as_it_was(
        self, stream: np.ndarray[Any, Any]
    ) -> None:
        """Values other than 0 and 1 and empty streams are refused before anything is recorded."""
        mon = ActivityMonitor(drift_threshold=0.05)
        ones = np.array([1, 0, 1, 0], dtype=np.uint8)
        mon.observe(ones, reference=ones)
        before = (mon.mean_density, mon.mean_scc, mon.current_zone, mon.drift_active)
        assert before[1] == 1.0
        with pytest.raises(ValueError, match="bits_a"):
            mon.observe(stream, reference=stream)
        assert (mon.mean_density, mon.mean_scc, mon.current_zone, mon.drift_active) == before

    def test_scc_keeps_the_correlation_of_rare_events(self) -> None:
        """One event in each stream of 1,280,000 bits, at different places, gives minus one."""
        first, second = np.zeros((2, 1_280_000), dtype=np.uint8)
        first[0] = second[1] = 1
        assert ActivityMonitor().observe(first, reference=second)["scc"] == -1.0

    def test_mean_scc_within_bounds(self) -> None:
        """The mean SCC stays within -1 and 1."""
        mon = ActivityMonitor()
        a = np.array([1, 0, 1, 0, 1, 0, 1, 0], dtype=np.uint8)
        mon.observe(a, reference=a)
        assert -1.0 <= mon.mean_scc <= 1.0

    def test_drift_active_property(self) -> None:
        """The drift flag reports an active drift."""
        mon = ActivityMonitor(drift_threshold=0.2)
        a = np.array([1, 0, 1, 1, 0, 0, 1, 0], dtype=np.uint8)
        for _ in range(50):
            mon.observe(a, reference=a)
        assert mon.drift_active is True
