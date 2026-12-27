# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Spike waveform shape analysis

"""Spike waveform shape analysis."""

from __future__ import annotations

from typing import Any
import numpy as np


def waveform_width(waveform: np.ndarray[Any, Any], dt: float = 1.0 / 30000) -> float:
    """Trough-to-peak width (seconds). Bartho et al. 2004.

    Measures time from waveform minimum to subsequent maximum. NaN when the waveform ends with its
    minimum or holds a sample that is not a number.
    """
    trough = np.argmin(waveform)
    if trough >= waveform.size - 1 or np.isnan(waveform[trough]):
        return float("nan")
    peak = trough + np.argmax(waveform[trough:])
    return float((peak - trough) * dt)


def waveform_amplitude(waveform: np.ndarray[Any, Any]) -> float:
    """Peak-to-trough amplitude. Bartho et al. 2004."""
    return float(np.max(waveform) - np.min(waveform))


def waveform_repolarization_slope(waveform: np.ndarray[Any, Any], dt: float = 1.0 / 30000) -> float:
    """Repolarization slope: max dV/dt after trough. Bean 2007."""
    trough = np.argmin(waveform)
    if trough >= waveform.size - 2:
        return float("nan")
    post_trough = waveform[trough:]
    dv = np.diff(post_trough) / dt
    return float(np.max(dv))


def waveform_recovery_slope(waveform: np.ndarray[Any, Any], dt: float = 1.0 / 30000) -> float:
    """Recovery slope: dV/dt during return to baseline after peak. Bean 2007."""
    trough = np.argmin(waveform)
    if trough >= waveform.size - 1:
        return float("nan")
    peak = trough + np.argmax(waveform[trough:])
    if peak >= waveform.size - 2:
        return float("nan")
    # The guard above ensures peak <= size - 3, so post_peak spans at least
    # three samples and np.diff yields at least two -- dv is never empty here.
    post_peak = waveform[peak:]
    dv = np.diff(post_peak) / dt
    return float(np.min(dv))


def waveform_halfwidth(waveform: np.ndarray[Any, Any], dt: float = 1.0 / 30000) -> float:
    """Return how long the trough of a spike is deeper than half of its depth.

    The width at half amplitude, one of the two durations by which extracellular spikes are told
    apart (Bartho et al. 2004, doi:10.1152/jn.01170.2003). The baseline is zero. Between two samples
    the waveform is taken as a straight line, so the width is not bound to whole samples.

    Parameters
    ----------
    waveform : np.ndarray[Any, Any]
        Voltage of one spike, one value per sample.
    dt : float, default=1.0 / 30000
        Time between two samples in seconds.

    Returns
    -------
    float
        Time in seconds between the crossings of half of the depth next to the trough. NaN when the
        waveform does not go below zero or does not cross half of the depth on both sides.
    """
    voltage = np.asarray(waveform, dtype=np.float64)
    trough = int(np.argmin(voltage))
    half = voltage[trough] / 2.0
    above = np.flatnonzero(voltage >= half)
    before, after = above[above < trough], above[above > trough]
    if voltage[trough] >= 0 or before.size == 0 or after.size == 0:
        return float("nan")
    left, right = before[-1], after[0]
    start = left + (voltage[left] - half) / (voltage[left] - voltage[left + 1])
    end = right - (voltage[right] - half) / (voltage[right] - voltage[right - 1])
    return float((end - start) * dt)


def waveform_pt_ratio(waveform: np.ndarray[Any, Any]) -> float:
    """Peak-to-trough ratio. Bartho et al. 2004.

    Ratio of post-trough peak amplitude to trough amplitude.
    """
    trough = np.argmin(waveform)
    trough_val = abs(waveform[trough])
    if trough >= waveform.size - 1 or trough_val < 1e-30:
        return float("nan")
    peak_val = np.max(waveform[trough:])
    return float(abs(peak_val) / trough_val)
