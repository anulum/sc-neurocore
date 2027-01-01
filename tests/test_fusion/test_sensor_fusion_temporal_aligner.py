# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestTemporalAligner from former test_sensor_fusion.py

"""Focused suite: TestTemporalAligner from former test_sensor_fusion.py."""

from __future__ import annotations

import numpy as np
import pytest
from sc_neurocore.fusion.sensor_fusion import (
    EventStream,
    SensorModality,
    TemporalAligner,
)


class TestTemporalAligner:
    """Aligning and windowing event streams in time."""

    def test_align_overlapping(self) -> None:
        """Overlapping streams are cut to their common span."""
        aligner = TemporalAligner(window_us=1000.0)
        s1 = EventStream(
            SensorModality.DVS,
            timestamps=np.array([100, 200, 300, 400, 500], dtype=np.float64),
            addresses=np.arange(5),
            polarities=np.ones(5, dtype=np.int8),
        )
        s2 = EventStream(
            SensorModality.TACTILE,
            timestamps=np.array([200, 300, 400, 500, 600], dtype=np.float64),
            addresses=np.arange(5),
            polarities=np.ones(5, dtype=np.int8),
        )
        aligned = aligner.align([s1, s2])
        assert len(aligned) == 2
        for a in aligned:
            assert float(a.timestamps[0]) >= 200
            assert float(a.timestamps[-1]) <= 500

    def test_slice_windows(self) -> None:
        """A stream is sliced into at least three windows."""
        aligner = TemporalAligner(window_us=200.0)
        s = EventStream(
            SensorModality.DVS,
            timestamps=np.array([0, 100, 200, 300, 400, 500, 600], dtype=np.float64),
            addresses=np.arange(7),
            polarities=np.ones(7, dtype=np.int8),
        )
        windows = aligner.slice_windows(s)
        assert len(windows) >= 3

    def test_empty_alignment(self) -> None:
        """Aligning nothing gives nothing."""
        aligner = TemporalAligner()
        assert aligner.align([]) == []

    def test_align_non_overlapping_returns_streams_unchanged(self) -> None:
        """Streams that do not overlap are returned unchanged."""
        # Streams whose active spans do not overlap give t_min >= t_max, so
        # there is no common window and the originals are returned as-is.
        aligner = TemporalAligner(window_us=1000.0)
        early = EventStream(
            SensorModality.DVS,
            timestamps=np.array([100, 200], dtype=np.float64),
            addresses=np.arange(2),
            polarities=np.ones(2, dtype=np.int8),
        )
        late = EventStream(
            SensorModality.TACTILE,
            timestamps=np.array([300, 400], dtype=np.float64),
            addresses=np.arange(2),
            polarities=np.ones(2, dtype=np.int8),
        )
        aligned = aligner.align([early, late])
        assert aligned == [early, late]

    def test_slice_windows_single_event_returns_whole_stream(self) -> None:
        """A single-event stream is one window."""
        # A stream with fewer than two events cannot be windowed and is passed
        # through as a single window.
        aligner = TemporalAligner(window_us=200.0)
        s = EventStream(
            SensorModality.DVS,
            timestamps=np.array([100.0], dtype=np.float64),
            addresses=np.arange(1),
            polarities=np.ones(1, dtype=np.int8),
        )
        windows = aligner.slice_windows(s)
        assert windows == [s]

    def test_every_event_is_in_exactly_one_window(self) -> None:
        """The last event counts also when it opens a window, and gaps give no window."""
        times = np.array([0.0, 100.0, 200.0, 900.0, 1000.0])
        stream = EventStream(SensorModality.DVS, times, np.arange(5), np.ones(5))
        windows = TemporalAligner(window_us=200.0).slice_windows(stream)
        assert [w.timestamps.tolist() for w in windows] == [
            [0.0, 100.0],
            [200.0],
            [900.0],
            [1000.0],
        ]
        assert [w.addresses.tolist() for w in windows] == [[0, 1], [2], [3], [4]]

    def test_streams_without_events_are_aligned_as_they_are(self) -> None:
        """There is no common time without an event."""
        none = np.zeros(0)
        silent = EventStream(SensorModality.DVS, none, none, none)
        assert TemporalAligner().align([silent]) == [silent]

    @pytest.mark.parametrize("width", [0.0, -1.0, float("nan")])
    def test_a_window_without_width_is_refused(self, width: float) -> None:
        """Windows of no width would never reach the end."""
        with pytest.raises(ValueError, match="window_us must be positive"):
            TemporalAligner(window_us=width)
