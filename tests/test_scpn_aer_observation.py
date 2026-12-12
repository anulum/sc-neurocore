# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Absolute clocks for offline SCPN observations

"""Check simulated population activity and lossless clock conversion."""

from __future__ import annotations

import numpy as np
import pytest

from examples.scpn_aer_observation import event_window, monitor_raster, observe
from sc_neurocore.comm import AERTransfer


@pytest.mark.parametrize(
    "start,stop,drive,counts",
    [(0, 61, 23, [11, 5, 2, 0]), (6, 17, 12, [3, 2, 1, 0]), (0, 17, 0, [0, 0, 0, 0])],
)
def test_simulated_observation_windows(
    start: int, stop: int, drive: int, counts: list[int]
) -> None:
    """Keep late monitor offsets, concurrent events and inactive channels."""
    raster = monitor_raster(start, stop, drive, 0.001)
    transfer = AERTransfer(stop - start, 4, 0, int(bool(drive)), start * 1000, 1000)
    begin, end, events = event_window(raster, transfer, 1_000_000)
    assert (begin, end) == (start * 1_000_000, stop * 1_000_000)
    assert raster.sum(axis=0).tolist() == counts
    assert events == [
        (step * 1_000_000, channel)
        for step in range(start, drive)
        for channel, period in enumerate((2, 4, 8))
        if (step + 1) % period == 0
    ]


def test_fractional_spike_with_integral_bounds() -> None:
    """Reject the event even when both endpoints convert exactly."""
    raster = np.array([[0], [1], [0]], dtype=np.int8)
    with pytest.raises(ValueError, match="tick 700"):
        observe(raster, AERTransfer(3, 1, 0, 1, 600, 100), 3_000_000)


def test_nanosecond_precision_above_float_integer_range() -> None:
    """Keep the low bits of an absolute observation timestamp."""
    origin = 4_000_000_001
    assert event_window(
        np.ones((1, 1), dtype=np.int8), AERTransfer(1, 1, 0, 1, origin, 1), 256
    ) == (
        origin * 1_000_000_000 // 256,
        (origin + 1) * 1_000_000_000 // 256,
        [(origin * 1_000_000_000 // 256, 0)],
    )


def test_refuse_invalid_observation_window() -> None:
    """Reject inconsistent dimensions, clocks and empty inclusive durations."""
    transfer = AERTransfer(1, 1, 0, 0)
    silent = np.zeros((1, 1), dtype=np.int8)
    for raster, rate in ((silent, 0), (silent.T[:0], 1000), (silent, 1_000_000_000)):
        with pytest.raises(ValueError, match="positive clock|two nanoseconds"):
            event_window(raster, transfer, rate)
