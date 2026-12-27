# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Spike-LFP coupling: phase locking, coherence, phase

"""Spike-LFP coupling: phase locking, coherence, phase histograms.

The phase functions read the phase of the whole signal that they get. Filter the LFP to the band of
interest first; a broadband signal has no single phase.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.signal import csd, hilbert, welch

#: Below this number of samples not even two half-overlapping segments of two samples fit.
_SHORTEST_RECORDING = 9


def _averaged_coherence(
    x: np.ndarray[Any, Any], y: np.ndarray[Any, Any], dt: float, segment: int | None
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Return the magnitude-squared coherence averaged over half-overlapping Hann segments."""
    if not (np.isfinite(dt) and dt > 0.0):
        raise ValueError("dt must be finite and positive")
    n = min(x.size, y.size)
    if segment is None:
        if n < _SHORTEST_RECORDING:
            return np.array([]), np.array([])
        segment = 2 * n // 9  # eight segments
    elif not 2 <= segment <= 2 * n // 3:
        raise ValueError(
            f"segment must be at least 2 and fit twice into {n} samples with half overlap, "
            f"got {segment!r}"
        )
    settings: dict[str, Any] = {"fs": 1.0 / dt, "window": "hann", "nperseg": segment}
    a, b = x[:n].astype(np.float64), y[:n].astype(np.float64)
    freqs, cross = csd(a, b, **settings)
    power = welch(a, **settings)[1] * welch(b, **settings)[1]
    coherence = np.divide(np.abs(cross) ** 2, power, out=np.zeros_like(power), where=power > 0.0)
    return np.minimum(coherence, 1.0), freqs


def _phase(lfp_signal: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """Return the phase of the analytic signal of the LFP without its mean."""
    # The mean of equal samples can differ from them by a rounding error, so it cannot tell.
    if np.all(lfp_signal[1:] == lfp_signal[:-1]):
        raise ValueError("lfp_signal is constant and has no phase")
    centred = lfp_signal.astype(np.float64) - lfp_signal.mean()
    phase: np.ndarray[Any, Any] = np.angle(hilbert(centred))
    return phase


def phase_locking_value(
    binary_train: np.ndarray[Any, Any], lfp_signal: np.ndarray[Any, Any]
) -> float:
    """Compute the phase-locking value between spikes and the LFP phase.

    It is ``|mean(exp(i * phase))|`` over the phases of the analytic signal at the spikes: 1 when
    all spikes fall on one phase, near 0 when they fall on any.

    Parameters
    ----------
    binary_train : np.ndarray[Any, Any]
        Spike train; a positive sample is a spike.
    lfp_signal : np.ndarray[Any, Any]
        Signal with the same time steps, filtered to one band.

    Returns
    -------
    float
        Value in [0, 1]; 0 without spikes.

    Raises
    ------
    ValueError
        If the signal is constant.
    """
    n = min(binary_train.size, lfp_signal.size)
    spikes = binary_train[:n] > 0
    if not np.any(spikes):
        return 0.0
    return float(np.abs(np.mean(np.exp(1j * _phase(lfp_signal[:n])[spikes]))))


def spike_field_coherence(
    binary_train: np.ndarray[Any, Any],
    lfp_signal: np.ndarray[Any, Any],
    dt: float = 0.001,
    segment: int | None = None,
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Compute the magnitude-squared coherence between a spike train and the LFP.

    ``|S_xy|^2 / (S_xx * S_yy)`` needs spectra that are averaged over segments; of a single one it
    is 1 at every frequency. The segments overlap by half and carry a Hann window (Welch 1967).
    Independent signals give about 1 divided by the number of segments and not 0.

    Parameters
    ----------
    binary_train : np.ndarray[Any, Any]
        Spike train.
    lfp_signal : np.ndarray[Any, Any]
        Signal with the same time steps.
    dt : float, default=0.001
        Time step (s).
    segment : int | None, default=None
        Samples per segment; ``None`` cuts the recording into eight segments.

    Returns
    -------
    tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]
        Coherence in [0, 1] and the frequencies (Hz); 0 where one of the signals has no power, and
        two empty arrays for fewer than nine samples.

    Raises
    ------
    ValueError
        If the segment does not fit twice into the recording, or ``dt`` is not above zero.
    """
    return _averaged_coherence(binary_train, lfp_signal, dt, segment)


def spike_phase_histogram(
    binary_train: np.ndarray[Any, Any], lfp_signal: np.ndarray[Any, Any], n_bins: int = 36
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Count the spikes by the LFP phase at which they fall.

    Parameters
    ----------
    binary_train : np.ndarray[Any, Any]
        Spike train; a positive sample is a spike.
    lfp_signal : np.ndarray[Any, Any]
        Signal with the same time steps, filtered to one band.
    n_bins : int, default=36
        Number of equal bins between -pi and pi.

    Returns
    -------
    tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]
        Counts and the centres of the bins (rad).

    Raises
    ------
    ValueError
        If the signal is constant or there is no bin.
    """
    if n_bins < 1:
        raise ValueError("n_bins must be at least 1")
    n = min(binary_train.size, lfp_signal.size)
    spike_phases = _phase(lfp_signal[:n])[binary_train[:n] > 0]
    edges = np.linspace(-np.pi, np.pi, n_bins + 1)
    hist, _ = np.histogram(spike_phases, bins=edges)
    centers = (edges[:-1] + edges[1:]) / 2
    return hist, centers
