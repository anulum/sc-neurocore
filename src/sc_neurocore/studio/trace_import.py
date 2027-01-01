# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Validation and analysis of an imported voltage trace

"""Preserve measured samples and explicit timestamps for trace overlays."""

from __future__ import annotations

from collections.abc import Mapping
from math import isfinite
from typing import Any

import numpy as np
from numpy.typing import NDArray


class TraceImportError(ValueError):
    """An imported voltage trace cannot be interpreted without changing its meaning."""


def _finite(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TraceImportError(f"{field} must contain finite numbers")
    try:
        number = float(value)
    except OverflowError as exc:
        raise TraceImportError(f"{field} must contain finite numbers") from exc
    if not isfinite(number):
        raise TraceImportError(f"{field} must contain finite numbers")
    return number


def _time_axis(value: object, size: int, dt: float) -> NDArray[np.float64]:
    if value is None:
        with np.errstate(over="ignore"):
            times = np.arange(size, dtype=np.float64) * dt
        if not np.isfinite(times[-1]):
            raise TraceImportError("The fallback timestep produces a non-finite timestamp")
        return times
    if not isinstance(value, list) or len(value) != size:
        raise TraceImportError("Supply one time value in milliseconds for each voltage sample")
    times = np.array([_finite(sample, "Time") for sample in value], dtype=np.float64)
    if np.any(times[1:] <= times[:-1]):
        raise TraceImportError("Trace timestamps must increase strictly")
    return times


def import_voltage_trace(data: Mapping[str, object]) -> dict[str, Any]:
    """Preserve an imported trace and derive its comparison statistics.

    Parameters
    ----------
    data : Mapping[str, object]
        Voltage samples, optional millisecond timestamps, and the fallback
        millisecond spacing for a trace without timestamps.

    Returns
    -------
    dict[str, Any]
        Time, voltage, threshold crossings and descriptive statistics.

    Raises
    ------
    TraceImportError
        If the trace is empty, non-finite, mismatched, or unsorted.
    """
    samples = data.get("voltage")
    if not isinstance(samples, list) or not samples:
        raise TraceImportError("Expected {voltage: [...], dt: float}")
    voltage = np.array([_finite(sample, "Voltage") for sample in samples], dtype=np.float64)
    dt = _finite(data.get("dt", 0.1), "Timestep")
    if dt <= 0:
        raise TraceImportError("Timestep must be positive")
    times = _time_axis(data.get("time"), voltage.size, dt)

    low, high = float(voltage.min()), float(voltage.max())
    scale = max(abs(low), abs(high)) or 1.0
    # Compute differences and moments in a bounded domain even for finite values
    # whose squared magnitudes do not fit in binary64.
    normalized = voltage / scale
    mean, std = float(normalized.mean()), float(normalized.std())
    threshold = mean + 2 * std
    threshold_estimate = threshold * scale
    if not isfinite(threshold_estimate):
        raise TraceImportError("The estimated spike threshold exceeds the finite numeric range")
    crossings = np.where(np.diff(np.sign(normalized - threshold)) > 0)[0]
    return {
        "time": times.tolist(),
        "voltage": voltage.tolist(),
        "spikes": crossings.tolist(),
        "spike_count": len(crossings),
        "dt": dt,
        "stats": {
            "mean": round(mean * scale, 2),
            "std": round(std * scale, 2),
            "min": round(low, 2),
            "max": round(high, 2),
            "threshold_estimate": round(threshold_estimate, 2),
        },
    }
