# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the limits of event binning

"""Events outside the sensor, after the duration or absent, for spike trains and for frames."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from sc_neurocore.sensors import DVSLoader, events_to_frames, events_to_spike_trains

Convert = Callable[..., npt.NDArray[Any]]
BOTH = pytest.mark.parametrize("convert", [events_to_spike_trains, events_to_frames])


def _events(*rows: tuple[int, int, int, int]) -> npt.NDArray[Any]:
    """Return events given as x, y, time and polarity."""
    return DVSLoader().from_numpy(np.array(rows, dtype=np.int64).reshape(-1, 4))


@BOTH
@pytest.mark.parametrize(("x", "y"), [(4, 0), (0, 3), (-1, 1), (1, -1)])
def test_an_event_outside_the_sensor_is_refused(convert: Convert, x: int, y: int) -> None:
    """No event moves to the pixel or to the channel of another one."""
    message = rf"event 1 at x={x}, y={y} lies outside the 4 x 3 sensor"
    with pytest.raises(ValueError, match=message):
        convert(_events((3, 2, 0, 1), (x, y, 5, 1)), 4, 3)


@BOTH
def test_events_after_the_duration_are_left_out(convert: Convert) -> None:
    """The time runs from the first event, and the last bin holds only its own events."""
    events = _events(*((0, 0, 500 + 1000 * k, 1) for k in range(10)))
    binned = convert(events, 2, 2, dt_us=1000, duration_us=3000)
    assert binned.reshape(3, -1).sum(axis=1).tolist() == [1, 1, 1]


@BOTH
def test_a_duration_longer_than_the_recording_adds_empty_bins(convert: Convert) -> None:
    """A duration that is no multiple of the bin is rounded up to whole bins."""
    binned = convert(_events((1, 1, 0, 0)), 2, 2, dt_us=1000, duration_us=2500)
    assert binned.reshape(3, -1).sum(axis=1).tolist() == [1, 0, 0]


@BOTH
def test_no_events_give_empty_bins(convert: Convert) -> None:
    """A recording without events has one empty bin, or as many as the duration holds."""
    none = _events()
    assert convert(none, 2, 2).shape[0] == 1
    assert convert(none, 2, 2, dt_us=1000, duration_us=4000).sum() == 0
    assert convert(none, 2, 2, dt_us=1000, duration_us=4000).shape[0] == 4


@BOTH
@pytest.mark.parametrize(
    "wrong", [{"width": 0}, {"height": 0}, {"dt_us": 0.0}, {"dt_us": float("nan")}]
)
def test_sizes_that_are_not_positive_are_refused(convert: Convert, wrong: dict[str, float]) -> None:
    """A sensor needs pixels, and a bin needs a length."""
    with pytest.raises(ValueError, match="must be positive"):
        convert(_events((0, 0, 0, 1)), **{"width": 2, "height": 2, **wrong})


def test_every_event_reaches_its_own_pixel_and_channel() -> None:
    """Trains hold ON before OFF, frames OFF before ON, both row by row."""
    events = _events((3, 0, 0, 1), (0, 2, 1000, 0), (0, 2, 1200, 0), (2, 1, 2000, -1))
    trains = events_to_spike_trains(events, 4, 3, dt_us=1000)
    assert np.argwhere(trains).tolist() == [[0, 3], [1, 12 + 8], [2, 12 + 6]]
    frames = events_to_frames(events, 4, 3, dt_us=1000)
    assert np.argwhere(frames).tolist() == [[0, 1, 0, 3], [1, 0, 2, 0], [2, 0, 1, 2]]
    assert frames[1, 0, 2, 0] == 2.0


@BOTH
@pytest.mark.parametrize("duration_us", [None, 3000.0])
@pytest.mark.parametrize(
    ("event", "message"),
    [
        ((1.5, 0.0, 0.0, 1.0), "event 1 has x=1.5, which int64 cannot hold exactly"),
        ((0.0, np.nan, 0.0, 1.0), "event 1 has y=nan, which int64 cannot hold exactly"),
        ((0.0, 0.0, np.nan, 1.0), "event 1 has t=nan, which is not finite"),
        ((0.0, 0.0, np.inf, 1.0), "event 1 has t=inf, which is not finite"),
        ((0.0, 0.0, 0.0, np.nan), "event 1 has p=nan, which is not finite"),
    ],
)
def test_an_event_without_a_pixel_or_a_time_is_refused(
    convert: Convert, duration_us: float | None, event: tuple[float, ...], message: str
) -> None:
    """Fields of real numbers may hold what no sensor sends; it does not become another event."""
    fields = np.dtype([(name, np.float64) for name in "xytp"])
    whole = np.array([(1.0, 1.0, 0.0, 1.0)], dtype=fields)
    assert convert(whole, 2, 2, duration_us=duration_us).sum() == 1
    events = np.array([(1.0, 1.0, 0.0, 1.0), event], dtype=fields)
    with pytest.raises(ValueError, match=message):
        convert(events, 2, 2, duration_us=duration_us)
