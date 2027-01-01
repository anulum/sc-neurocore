# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Frequency response and discrete sampling limits

"""Measure the response to a signed current on the simulator's actual clock."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from sc_neurocore.studio.analysis_contract import (
    MODEL_DEFINED_UNIT,
    DomainStatus,
    MetricContract,
    attach_contract,
)

FREQUENCY_RESPONSE_DEPTH = 0.5
FREQUENCY_RESPONSE_MIN_CYCLES = 1
PHASE_REFERENCE = "signed-drive-maximum"
MIN_PHASE_VECTOR_STRENGTH = 0.01

PointStatus = Literal[
    "insufficient_sampling", "incomplete_cycle", "silent", "phase_unresolved", "measured"
]


@dataclass(frozen=True, slots=True)
class _Point:
    """A response estimate or the reason the clock or spike train could not determine it."""

    status: PointStatus
    cycles: int
    samples_per_period: float | None
    rate_hz: float | None = None
    modulation_hz: float | None = None
    phase_lag_deg: float | None = None
    vector_strength: float | None = None
    phase_quantization_deg: float | None = None


def _sampling_refusal(freq_hz: float, step_ms: float) -> _Point | None:
    """Identify points at and above the effective Nyquist frequency."""
    if freq_hz < 500.0 / step_ms:
        return None
    return _Point("insufficient_sampling", 0, (1000.0 / step_ms) / freq_hz)


def _rate_modulation(
    spikes: Sequence[int], step_ms: float, n_steps: int, freq_hz: float, bias: float
) -> _Point:
    """Measure the first harmonic over whole cycles on the effective simulation clock.

    The phase reference is the signed drive's maximum, at π/2 for positive
    bias and −π/2 for negative bias. A phase requires resolved modulation.
    Spike locations use the post-step clock, with a half-step phase bound.
    """
    period_ms = 1000.0 / freq_hz
    samples = period_ms / step_ms
    samples_per_period = samples if math.isfinite(samples) else None
    outside_domain = _sampling_refusal(freq_hz, step_ms)
    if outside_domain is not None:
        return outside_domain
    # Tolerance for a whole number of cycles represented on a log-spaced grid.
    cycles = math.floor(n_steps * step_ms / period_ms + 1e-9)
    if cycles < FREQUENCY_RESPONSE_MIN_CYCLES:
        return _Point("incomplete_cycle", cycles, samples_per_period)
    window_ms = cycles * period_ms
    times = (np.asarray(spikes, dtype=np.float64) + 1.0) * step_ms
    times = times[times <= window_ms]
    if times.size == 0:
        return _Point("silent", cycles, samples_per_period, rate_hz=0.0, modulation_hz=0.0)

    z = complex(np.sum(np.exp(-2j * np.pi * (times / period_ms))))
    rate = 1000.0 * times.size / window_ms
    modulation = 2000.0 * abs(z) / window_ms
    strength = min(1.0, abs(z) / times.size)
    if strength < MIN_PHASE_VECTOR_STRENGTH:
        return _Point(
            "phase_unresolved",
            cycles,
            samples_per_period,
            rate,
            modulation,
            vector_strength=strength,
        )
    drive_peak = math.copysign(90.0, bias)
    lag = (-math.degrees(math.atan2(z.imag, z.real)) - drive_peak + 180.0) % 360.0 - 180.0
    return _Point(
        "measured",
        cycles,
        samples_per_period,
        rate,
        modulation,
        lag,
        strength,
        180.0 * (step_ms / period_ms),
    )


def _contract(total: int, measured: int) -> MetricContract:
    """Describe the numerical conventions and the domain of the emitted sweep."""
    domain: DomainStatus = (
        "empty" if measured == 0 else "complete" if measured == total else "partial"
    )
    return MetricContract(
        kind="frequency-response",
        definition=(
            "drive I(t) = bias · (1 + depth · sin(2π f t)) from phase 0. Over the largest "
            "whole number of drive cycles in the run, rate = spikes / window, "
            "modulation = 2|Σ exp(−2πi f t_k)| / window (first harmonic of the rate), "
            "gain = modulation / (depth · |bias|), phase lag relative to the signed drive's "
            "maximum = −arg Σ exp(−2πi f t_k) − sign(bias) · 90°, "
            "vector strength = |Σ exp(−2πi f t_k)| / spikes"
        ),
        units={
            "frequencies_hz": "Hz",
            "rates": "Hz",
            "modulation_hz": "Hz",
            "gain": f"Hz per {MODEL_DEFINED_UNIT}",
            "phase_lag_deg": "degrees",
            "phase_quantization_deg": "degrees",
            "samples_per_period": "samples",
            "vector_strength": "dimensionless",
            "bias": MODEL_DEFINED_UNIT,
            "amplitude": MODEL_DEFINED_UNIT,
        },
        applicability=(
            "frequency must be strictly below half the effective sample rate (>2 samples per period)",
            "at least one whole drive cycle must fit the run",
            "the window includes the onset transient",
        ),
        limitations=(
            "the gain measures only the first harmonic",
            "phase is undefined at vector strength below 0.01 or without spikes",
            "phase quantization gives the half-step angular resolution of a spike time",
        ),
        domain=domain,
        domain_detail={"frequencies": total, "measured": measured},
    )


def _gain(modulation_hz: float | None, amplitude: float) -> float | None:
    """Refuse a gain that exceeds the numeric range of the API response."""
    if modulation_hz is None:
        return None
    gain = modulation_hz / amplitude
    if not math.isfinite(gain):
        raise ValueError("gain exceeds the numerical range at this modulation amplitude")
    return gain


def frequency_response(
    simulate_fn: Callable[..., dict[str, Any]],
    base_config: dict[str, Any],
    freq_min: float = 1.0,
    freq_max: float = 100.0,
    n_freqs: int = 20,
    bias: float = 10.0,
    depth: float = FREQUENCY_RESPONSE_DEPTH,
    *,
    effective_step_ms: float | None = None,
) -> dict[str, Any]:
    """Measure how firing rate follows a sinusoidal modulation of a signed bias.

    The drive is ``bias · (1 + depth · sin(2π f t))``. Gain is the amplitude of
    the rate's first harmonic divided by the absolute modulating amplitude.
    Phase lags the signed drive's maximum and is omitted below a vector
    strength of 0.01. Report the half-step phase quantization bound where
    phase is measured. A sweep point needs a whole cycle and strictly more
    than two samples per period on the simulator's effective clock. When
    its resolved step is known before simulation, omit aliasing points
    before constructing the drive. Recheck measured points on the clock
    returned by the simulator.

    Parameters
    ----------
    simulate_fn : Callable[..., dict[str, Any]]
        Runs the supplied sine drive and returns spike indices, the observed
        step duration in milliseconds, and number of steps.
    base_config : dict[str, Any]
        Common simulation inputs. The sweep sets the current modulation,
        bias, protocol and frequency for each run.
    freq_min : float, default=1.0
        Lowest frequency in Hz, positive.
    freq_max : float, default=100.0
        Highest frequency in Hz; equal to the lowest one for a single frequency.
    n_freqs : int, default=20
        Number of logarithmically spaced observations.
    bias : float, default=10.0
        Current of the operating point, not zero.
    depth : float, default=FREQUENCY_RESPONSE_DEPTH
        Share of the current that is modulated, between zero and one.
    effective_step_ms : float | None, default=None
        Optional clock resolved from the request before entering the simulator.

    Returns
    -------
    dict[str, Any]
        Sweep columns, the stated phase reference, and the metric contract.

    Raises
    ------
    ValueError
        The drive, frequency range, or effective sampling clock is invalid,
        or the gain at the supplied modulation amplitude is not representable.
    """
    amplitude = depth * abs(bias)
    if not math.isfinite(bias) or bias == 0.0:
        raise ValueError("the frequency response needs a non-zero, finite bias current")
    if not 0.0 < depth < 1.0 or amplitude == 0.0:
        raise ValueError("depth must lie in (0, 1) and give a non-zero modulation amplitude")
    if not 0.0 < freq_min <= freq_max or not math.isfinite(freq_max) or n_freqs < 1:
        raise ValueError("frequency sweep needs positive finite bounds in ascending order")
    if effective_step_ms is not None and (
        not math.isfinite(effective_step_ms) or effective_step_ms <= 0.0
    ):
        raise ValueError("the frequency response needs a positive effective simulation step")
    freqs: list[float] = (
        [freq_min] * n_freqs
        if freq_min == freq_max
        else np.geomspace(freq_min, freq_max, n_freqs).tolist()
    )
    points: list[_Point] = []
    for freq in freqs:
        if effective_step_ms is not None:
            outside_domain = _sampling_refusal(freq, effective_step_ms)
            if outside_domain is not None:
                points.append(outside_domain)
                continue
        result = simulate_fn(
            **{
                **base_config,
                "current": depth * bias,
                "bias": bias,
                "protocol": "sine",
                "frequency_hz": freq,
            }
        )
        step_ms = float(result["observation"]["dt"])
        if not math.isfinite(step_ms) or step_ms <= 0.0:
            raise ValueError("the frequency response needs a positive effective simulation step")
        points.append(
            _rate_modulation(result["spikes"], step_ms, int(result["n_steps"]), float(freq), bias)
        )

    payload = {
        "frequencies_hz": freqs,
        "rates": [point.rate_hz for point in points],
        "modulation_hz": [point.modulation_hz for point in points],
        "gain": [_gain(point.modulation_hz, amplitude) for point in points],
        "phase_lag_deg": [point.phase_lag_deg for point in points],
        "phase_reference": PHASE_REFERENCE,
        "phase_quantization_deg": [point.phase_quantization_deg for point in points],
        "minimum_phase_vector_strength": MIN_PHASE_VECTOR_STRENGTH,
        "samples_per_period": [point.samples_per_period for point in points],
        "point_status": [point.status for point in points],
        "vector_strength": [point.vector_strength for point in points],
        "cycles": [point.cycles for point in points],
        "bias": bias,
        "depth": depth,
        "amplitude": amplitude,
    }
    return attach_contract(
        payload, _contract(len(points), sum(point.rate_hz is not None for point in points))
    )
