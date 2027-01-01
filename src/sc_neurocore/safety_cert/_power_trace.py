# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Measured rail energy within compiler execution windows

"""Integrate sampled rail power inside the captured FPGA busy windows."""

from __future__ import annotations

import csv
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from io import StringIO
from math import fsum, isclose, isfinite
from typing import TypedDict

_COLUMNS = ["time_s", "voltage_v", "current_a", "busy"]


@dataclass(frozen=True)
class CaptureLimits:
    """Sample gap, absolute channel errors and absolute trigger alignment error in SI units."""

    max_sample_gap_s: float
    voltage_error_v: float
    current_error_a: float
    trigger_error_s: float


class WindowEnergy(TypedDict):
    """Nominal window and energy interval, with seconds and joules in the field names."""

    start_s: float
    stop_s: float
    energy_j: float
    lower_j: float
    upper_j: float


@dataclass(frozen=True)
class _Samples:
    """Synchronous timestamps, busy levels and three sample power profiles."""

    time: list[float]
    busy: list[bool]
    nominal: list[float]
    lower: list[float]
    upper: list[float]


def _read_samples(data: bytes, limits: CaptureLimits) -> _Samples:
    """Parse the normalised CSV and validate every sample and gap."""
    rows = csv.reader(StringIO(data.decode("utf-8"), newline=""), strict=True)
    if next(rows, None) != _COLUMNS:
        raise ValueError(f"CSV header must be {','.join(_COLUMNS)}")
    samples = _Samples([], [], [], [], [])
    for row in rows:
        if len(row) != len(_COLUMNS) or row[3] not in ("0", "1"):
            raise ValueError(f"CSV line {rows.line_num} must contain three numbers and busy 0 or 1")
        time, voltage, current = map(float, row[:3])
        if not all(map(isfinite, (time, voltage, current))) or min(voltage, current) < 0:
            raise ValueError(f"CSV line {rows.line_num} has invalid time, voltage or current")
        if samples.time:
            gap = time - samples.time[-1]
            if gap <= 0 or (
                gap > limits.max_sample_gap_s and not isclose(gap, limits.max_sample_gap_s)
            ):
                raise ValueError(
                    f"CSV line {rows.line_num} has a non-increasing time or excessive gap"
                )
        upper = (voltage + limits.voltage_error_v) * (current + limits.current_error_a)
        if not isfinite(upper):
            raise ValueError(f"CSV line {rows.line_num} exceeds the power range")
        samples.time.append(time)
        samples.busy.append(row[3] == "1")
        samples.nominal.append(voltage * current)
        samples.lower.append(
            max(0.0, voltage - limits.voltage_error_v) * max(0.0, current - limits.current_error_a)
        )
        samples.upper.append(upper)
    if not samples.time or samples.busy[0] or samples.busy[-1]:
        raise ValueError("Capture must start and end with samples at busy=0")
    return samples


def _integral(times: list[float], power: list[float], start: float, stop: float) -> float:
    """Integrate linear sample power over an interval clipped at its endpoints."""
    if start >= stop:
        return 0.0
    first = bisect_right(times, start) - 1
    last = bisect_left(times, stop)
    areas = []
    for left in range(first, last):
        time_left, time_right = times[left : left + 2]
        lo, hi = max(start, time_left), min(stop, time_right)
        power_left, power_right = power[left : left + 2]
        slope_delta = power_right - power_left
        at_lo = power_left + slope_delta * ((lo - time_left) / (time_right - time_left))
        at_hi = power_left + slope_delta * ((hi - time_left) / (time_right - time_left))
        areas.append((at_lo / 2 + at_hi / 2) * (hi - lo))
    return fsum(areas)


def _window(
    samples: _Samples, rise: int, fall: int, error_s: float, expected_s: float
) -> WindowEnergy:
    """Reduce one window and bound the integral over the edge brackets."""
    times = samples.time
    rise_lo, rise_hi = times[rise - 1] - error_s, times[rise] + error_s
    fall_lo, fall_hi = times[fall - 1] - error_s, times[fall] + error_s
    shortest, longest = max(0.0, fall_lo - rise_hi), fall_hi - rise_lo
    if not (
        (shortest <= expected_s or isclose(shortest, expected_s))
        and (expected_s <= longest or isclose(expected_s, longest))
    ):
        raise ValueError("Busy duration is inconsistent with the verified RTL cycle count")
    start = times[rise - 1] + (times[rise] - times[rise - 1]) / 2
    stop = times[fall - 1] + (times[fall] - times[fall - 1]) / 2
    energy = WindowEnergy(
        start_s=start,
        stop_s=stop,
        energy_j=_integral(times, samples.nominal, start, stop),
        lower_j=_integral(times, samples.lower, rise_hi, fall_lo),
        upper_j=_integral(times, samples.upper, rise_lo, fall_hi),
    )
    if not all(isfinite(energy[key]) for key in ("energy_j", "lower_j", "upper_j")):
        raise ValueError("Busy window exceeds the energy range")
    return energy


def integrate_busy_windows(
    data: bytes, limits: CaptureLimits, transactions: int, expected_s: float
) -> list[WindowEnergy]:
    """Integrate one acquisition, requiring every expected busy pulse.

    Parameters
    ----------
    data : bytes
        UTF-8 CSV with synchronous time, voltage, current and busy samples.
    limits : CaptureLimits
        Declared sample gap and absolute error limits.
    transactions : int
        Number of busy pulses expected from the workload.
    expected_s : float
        Busy duration from the verified cycle count and the capture clock.

    Returns
    -------
    list[WindowEnergy]
        Gross rail energy per transaction in acquisition order.

    Raises
    ------
    ValueError
        If the trace holds another number of pulses than there were transactions, or a pulse has no
        clear start or end.
    """
    samples = _read_samples(data, limits)
    edges = [
        right
        for right, (before, after) in enumerate(zip(samples.busy, samples.busy[1:]), start=1)
        if before != after
    ]
    if len(edges) != 2 * transactions:
        raise ValueError(f"Expected {transactions} busy pulses, found {len(edges) // 2}")
    error_s = limits.trigger_error_s
    end = samples.time[0]
    windows = []
    for rise, fall in zip(edges[::2], edges[1::2], strict=True):
        if samples.time[rise - 1] - error_s < end:
            raise ValueError("Busy edge brackets overlap or lack pre-trigger samples")
        end = samples.time[fall] + error_s
        if end > samples.time[-1]:
            raise ValueError("Busy edge bracket lacks post-trigger samples")
        windows.append(_window(samples, rise, fall, error_s, expected_s))
    return windows
