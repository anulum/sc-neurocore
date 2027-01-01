# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — DVS event camera pipeline

"""Turn the events of an event camera (DVS) into spike trains or frames.

An event is a row of a structured array: the pixel ``x`` and ``y``, the time ``t`` in microseconds
and the polarity ``p``, above zero for ON (brighter) and otherwise OFF (darker). Events come from
NumPy arrays or, with the optional package Tonic, from the data sets N-MNIST and DVS128 Gesture.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class DVSLoader:
    """Load and preprocess DVS event camera data.

    Attributes
    ----------
    width : int, default=346
        Sensor width in pixels.
    height : int, default=260
        Sensor height in pixels.
    """

    width: int = 346
    height: int = 260

    @property
    def n_pixels(self) -> int:
        """Return the total number of pixels in the DVS frame."""
        return self.width * self.height

    def from_numpy(self, events: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Give events the named fields that the conversions read.

        Parameters
        ----------
        events : np.ndarray[Any, Any]
            Structured array with the fields ``x``, ``y``, ``t`` and ``p``, or a plain array whose
            first four columns are x, y, time and polarity. A plain array holds whole numbers, also
            as floats. A fraction of a microsecond points to times in seconds or milliseconds;
            cutting it off would put a whole recording into the first bin.

        Returns
        -------
        np.ndarray[Any, Any]
            Structured array; a structured input comes back as it is.

        Raises
        ------
        ValueError
            If the array has neither named fields nor four columns, or if ``int32`` cannot hold an
            x or y, ``int64`` a time or ``int8`` a polarity of a plain array exactly.
        """
        if events.dtype.names is not None:
            return events
        if events.ndim == 2 and events.shape[1] >= 4:
            dtype = np.dtype([("x", np.int32), ("y", np.int32), ("t", np.int64), ("p", np.int8)])
            structured = np.zeros(events.shape[0], dtype=dtype)
            for column, name in enumerate("xytp"):
                structured[name] = _as_integers(events[:, column], name, dtype[name])
            return structured
        raise ValueError("Events must be structured array or (N, 4+) array with x, y, t, p columns")

    def from_tonic(self, dataset_name: str, index: int = 0) -> tuple[np.ndarray[Any, Any], int]:
        """Load events from a Tonic dataset (requires tonic package).

        Parameters
        ----------
        dataset_name : str
            ``nmnist`` or ``dvs_gesture``. Tonic downloads the data set into ``./data``.
        index : int, default=0
            Sample index in the training part of the data set.

        Returns
        -------
        tuple[np.ndarray[Any, Any], int]
            The events of the sample and its class.

        Raises
        ------
        ImportError
            If Tonic is not installed.
        ValueError
            If the data set is unknown.
        """
        try:
            import tonic
        except ImportError:
            raise ImportError("pip install tonic") from None

        dataset_map = {  # pragma: no cover
            "nmnist": tonic.datasets.NMNIST,
            "dvs_gesture": tonic.datasets.DVSGesture,
        }
        cls = dataset_map.get(dataset_name)  # pragma: no cover
        if cls is None:  # pragma: no cover
            raise ValueError(f"Unknown dataset '{dataset_name}'. Options: {list(dataset_map)}")

        ds = cls(save_to="./data", train=True)  # pragma: no cover
        events, target = ds[index]  # pragma: no cover
        return self.from_numpy(events), target  # pragma: no cover


def _as_integers(
    column: np.ndarray[Any, Any], name: str, dtype: np.dtype[Any]
) -> np.ndarray[Any, Any]:
    """Return a column of events in an integer type, or refuse a value that would change."""
    limits = np.iinfo(dtype)
    # Bounds as arrays: a Python number would take the type of the column, which may not hold it.
    lowest, beyond = np.array(limits.min), np.array(limits.max + 1)
    held = (column >= lowest) & (column < beyond) & (column == np.floor(column))
    if not held.all():
        first = int(np.argmin(held))
        raise ValueError(
            f"event {first} has {name}={column[first]}, which {dtype} cannot hold exactly"
        )
    return column.astype(dtype)


def _bin_events(
    events: np.ndarray[Any, Any], width: int, height: int, dt_us: float, duration_us: float | None
) -> tuple[int, tuple[np.ndarray[Any, Any], ...]]:
    """Return the number of bins, and bin, row, column and ON flag of every event in the duration."""
    if width < 1 or height < 1 or not dt_us > 0:
        raise ValueError("width, height and dt_us must be positive")
    x, y = (_as_integers(events[name], name, np.dtype(np.int64)) for name in ("x", "y"))
    outside = (x < 0) | (x >= width) | (y < 0) | (y >= height)
    if outside.any():
        first = int(np.argmax(outside))
        raise ValueError(
            f"event {first} at x={x[first]}, y={y[first]} lies outside the {width} x {height} sensor"
        )
    for name in ("t", "p"):
        finite = np.isfinite(events[name])
        if not finite.all():
            first = int(np.argmin(finite))
            raise ValueError(f"event {first} has {name}={events[name][first]}, which is not finite")
    elapsed = events["t"].astype(np.float64)
    if elapsed.size:
        elapsed -= elapsed.min()
    if duration_us is None:
        duration_us = float(elapsed.max(initial=0.0)) + dt_us
    n_bins = max(1, int(np.ceil(duration_us / dt_us)))
    inside = elapsed < duration_us
    bins = np.minimum((elapsed[inside] / dt_us).astype(np.int64), n_bins - 1)
    return n_bins, (bins, y[inside], x[inside], events["p"][inside] > 0)


def events_to_spike_trains(
    events: np.ndarray[Any, Any],
    width: int,
    height: int,
    dt_us: float = 1000.0,
    duration_us: float | None = None,
) -> np.ndarray[Any, Any]:
    """Convert DVS events to binary spike trains.

    Several events of one pixel and polarity in one bin make one spike.

    Parameters
    ----------
    events : np.ndarray[Any, Any]
        Structured array with the fields ``x``, ``y``, ``t`` and ``p``.
    width : int
        Sensor width in pixels.
    height : int
        Sensor height in pixels.
    dt_us : float, default=1000.0
        Length of a time bin in microseconds.
    duration_us : float | None, default=None
        Microseconds after the first event that the trains cover; later events are left out. None
        covers all events.

    Returns
    -------
    np.ndarray[Any, Any]
        Zeros and ones of shape ``(bins, 2 * width * height)``: first the ON channel of every pixel,
        row by row, then the OFF channels.
    """
    n_bins, (bins, rows, columns, on) = _bin_events(events, width, height, dt_us, duration_us)
    pixels = width * height
    spikes = np.zeros((n_bins, 2 * pixels), dtype=np.int8)
    spikes[bins, rows * width + columns + np.where(on, 0, pixels)] = 1
    return spikes


def events_to_frames(
    events: np.ndarray[Any, Any],
    width: int,
    height: int,
    dt_us: float = 10000.0,
    duration_us: float | None = None,
) -> np.ndarray[Any, Any]:
    """Count the DVS events of each pixel in frames.

    Parameters
    ----------
    events : np.ndarray[Any, Any]
        Structured array with the fields ``x``, ``y``, ``t`` and ``p``.
    width : int
        Sensor width in pixels.
    height : int
        Sensor height in pixels.
    dt_us : float, default=10000.0
        Length of a frame in microseconds.
    duration_us : float | None, default=None
        Microseconds after the first event that the frames cover; later events are left out. None
        covers all events.

    Returns
    -------
    np.ndarray[Any, Any]
        Event counts of shape ``(frames, 2, height, width)``. Channel 0 holds the OFF events and
        channel 1 the ON events; the spike trains have them the other way round.
    """
    n_frames, (bins, rows, columns, on) = _bin_events(events, width, height, dt_us, duration_us)
    frames = np.zeros((n_frames, 2, height, width), dtype=np.float32)
    np.add.at(frames, (bins, on.astype(np.int64), rows, columns), 1.0)
    return frames
