# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — ODE simulation engine for Studio Equation Playground

"""Equation-playground simulation with complete raw custody.

The state layout of an equation neuron is the set of variables the equations
declare; the run records every one of them at every step under the post-step
observation clock and returns the raw arrays next to a bounded display
projection (:mod:`sc_neurocore.studio.trace_projection`).
"""

from __future__ import annotations

import math
from fractions import Fraction
from numbers import Integral
from typing import Any

import numpy as np

from sc_neurocore.neurons.equation_builder import from_equations
from sc_neurocore.neurons.equation_names import names_as_read
from sc_neurocore.neurons.equation_refusals import EquationRefusal, EquationStateFailure
from sc_neurocore.neurons.seed_domain import DEFAULT_LFSR16_SEED
from sc_neurocore.studio.event_detection import DEFAULT_EVENT_DETECTION, EventDetection
from sc_neurocore.studio.state_layout import (
    StateObservationError,
    equation_state,
    observe_layout,
    read_variable,
    snapshot,
)
from sc_neurocore.studio.trace_projection import (
    MAX_PLOT_POINTS,
    RAW_ELEMENT_BUDGET,
    custody_payload,
)

MAX_STEPS = 100_000
ODE_MODEL_NAME = "ode"


def _step_limit(value: object) -> int:
    """Require a positive step count and normalize integer scalars for JSON."""
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError("max_steps must be a positive integer")
    return int(value)


def _requested_steps(duration: float, dt: float, *, legacy_clock: bool) -> int:
    """Count complete steps on the decimal input grid, preserving old replay counts.

    Dividing the input floats directly can drop the final sample, for example
    at 0.3 ms with a 0.1 ms clock. Exact ratios avoid admitting a partial
    step just below the boundary. Only previously sealed packs use truncation.
    """
    if legacy_clock:
        return int(duration / dt)
    return Fraction(str(duration)) // Fraction(str(dt))


def _isi_histogram(
    intervals: np.ndarray[Any, Any], dt: float
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Bin step gaps and express the edges in milliseconds."""
    bins = min(15, max(3, len(intervals) // 3))
    if np.ptp(intervals) == 0.0:
        centre = float(intervals[0]) * dt
        # Retain the usual 1 ms span for a single observed interval. Use
        # the step grid if the physical clock cannot represent those edges.
        physical_edges = np.linspace(centre - 0.5, centre + 0.5, bins + 1)
        if np.all(np.diff(physical_edges) > 0.0):
            return np.histogram(intervals * dt, bins=physical_edges)
    counts, step_edges = np.histogram(intervals, bins=bins)
    return counts, step_edges * dt


def _validate_observation(n_steps: int, dt: float, *, model: str = ODE_MODEL_NAME) -> None:
    """Require a positive, finite endpoint in milliseconds for all completed steps."""
    duration_ms = n_steps * dt
    if n_steps <= 0 or not math.isfinite(duration_ms) or duration_ms <= 0:
        from sc_neurocore.studio.model_run_contract import ModelInputError

        raise ModelInputError(
            model=model,
            field="duration",
            reason="the observation interval must be finite and positive",
        )


def _firing_rate_hz(count: int, n_steps: int, dt: float, *, model: str = ODE_MODEL_NAME) -> float:
    """Measure events per second over the completed steps, rounding only once.

    Converting a short window to seconds first can overflow the final rate
    even when it fits. Keep the clock as a ratio until the final division.
    """
    _validate_observation(n_steps, dt, model=model)
    numerator, denominator = float(dt).as_integer_ratio()
    try:
        return (1000 * count * denominator) / (int(n_steps) * numerator)
    except OverflowError as exc:
        from sc_neurocore.studio.model_run_contract import ModelInputError

        raise ModelInputError(
            model=model,
            field="duration",
            reason="the observation interval is too short for a finite firing rate",
        ) from exc


def _spike_stats(
    spike_indices: list[int], dt: float, n_steps: int, *, model: str = ODE_MODEL_NAME
) -> dict[str, Any]:
    """Measure firing over the full observation window.

    Parameters
    ----------
    spike_indices : list[int]
        Step indices of the observed spikes in time order.
    dt : float
        Positive step duration in milliseconds.
    n_steps : int
        Number of complete steps, including those without spikes.
    model : str, default=ODE_MODEL_NAME
        Identity to include in a refusal.

    Returns
    -------
    dict[str, Any]
        Rate in hertz without display rounding. The mean interval in
        milliseconds, its relative variation and the histogram require
        at least two spikes and are otherwise absent (``None``).

    Notes
    -----
    A called function raises ``ModelInputError`` if the observation has no positive finite duration
    or its rate cannot be represented as a finite number.
    """
    rate = _firing_rate_hz(len(spike_indices), n_steps, dt, model=model)
    if len(spike_indices) < 2:
        return {
            "rate_hz": rate,
            "isi_mean_ms": None,
            "isi_cv": None,
            "isi_histogram": None,
        }
    intervals = np.diff(spike_indices).astype(float)
    mean_steps = float(np.mean(intervals))
    isi_cv = float(np.std(intervals)) / mean_steps if mean_steps > 0.0 else 0.0
    counts, edges = _isi_histogram(intervals, dt)
    return {
        "rate_hz": rate,
        "isi_mean_ms": mean_steps * dt,
        "isi_cv": round(isi_cv, 4),
        "isi_histogram": {"counts": counts.tolist(), "edges": edges.tolist()},
    }


# Public name of the spike-statistics contract shared by every equation-run
# consumer (the bit-true comparison computes the same statistics on the
# kernel's spikes so the two runs are summarised identically).
spike_statistics = _spike_stats


def _sine_current_trace(
    steps: np.ndarray[Any, Any],
    *,
    current: float,
    dt: float,
    frequency_hz: float,
    bias: float,
    model: str,
) -> np.ndarray[Any, Any]:
    """Sample the sine with stable rounding and refuse non-finite drive values."""
    from sc_neurocore.studio.model_run_contract import ModelInputError

    with np.errstate(over="ignore", invalid="ignore"):
        # Keep the established order and sample bytes for ordinary replays.
        phase = 2 * np.pi * frequency_hz * (steps * dt) / 1000.0
        if not bool(np.all(np.isfinite(phase))):
            if current == 0.0 and math.isfinite(dt) and math.isfinite(frequency_hz):
                phase.fill(0.0)
            else:
                # Reconstruct the phase from bounded factors. This can recover
                # samples even when angular frequency or the undivided product
                # does not fit in float64.
                step_fraction, step_exponent = math.frexp(dt)
                frequency_fraction, frequency_exponent = math.frexp(frequency_hz)
                phase_scale = (math.tau / 1000.0) * step_fraction * frequency_fraction
                phase = np.ldexp(phase_scale * steps, step_exponent + frequency_exponent)
            if not bool(np.all(np.isfinite(phase))):
                raise ModelInputError(
                    model=model,
                    field="frequency_hz",
                    reason="sine phase exceeds the finite float64 range",
                )
        samples = bias + current * np.sin(phase)
    if not bool(np.all(np.isfinite(samples))):
        raise ModelInputError(
            model=model,
            field="current",
            reason="sine drive samples exceed the finite float64 range",
        )
    drive: np.ndarray[Any, Any] = samples
    return drive


def _make_current_trace(
    protocol: str,
    current: float,
    n_steps: int,
    dt: float = 0.1,
    frequency_hz: float = 10.0,
    step_onset: float = 0.2,
    step_offset: float = 0.8,
    ramp_start: float = 0.0,
    ramp_end: float | None = None,
    bias: float = 0.0,
    *,
    model: str = ODE_MODEL_NAME,
) -> np.ndarray[Any, Any]:
    """Generate a current injection trace for the given protocol.

    Parameters
    ----------
    protocol : str
        Constant, step, ramp, pulse or sine, written in lower case.
    current : float
        Drive level or sine amplitude.
    n_steps : int
        Number of complete steps.
    dt : float, default=0.1
        Step duration in milliseconds.
    frequency_hz : float, default=10.0
        Frequency of the sine wave.
    step_onset : float, default=0.2
        Fraction of the run before the step begins.
    step_offset : float, default=0.8
        Fraction of the run at which the step ends, exclusive.
    ramp_start : float, default=0.0
        First sample of the ramp.
    ramp_end : float | None, default=None
        Final level of the ramp. The default uses ``current``.
    bias : float, default=0.0
        Centre of the sine wave, ``I(t) = bias + current · sin(2π f t)``.
        Other protocols require zero.
    model : str, default=ODE_MODEL_NAME
        Identity to include in a refusal.

    Returns
    -------
    np.ndarray[Any, Any]
        One sample per step. A pulse train has at most five pulses.
        Any steps after the fifth period are idle.

    Raises
    ------
    ModelInputError
        When the protocol is unknown, a non-sine drive has a bias, or the
        sine cannot be sampled as finite values.
    """
    from sc_neurocore.studio.model_run_contract import SUPPORTED_PROTOCOLS, ModelInputError

    if bias != 0.0 and protocol != "sine":
        raise ModelInputError(
            model=model,
            field="bias",
            reason=f"a bias applies to the sine protocol only, not {protocol!r}",
        )
    I = np.zeros(n_steps)
    if protocol == "constant":
        I[:] = current
    elif protocol == "step":
        i0 = int(n_steps * step_onset)
        i1 = int(n_steps * step_offset)
        I[i0:i1] = current
    elif protocol == "ramp":
        end = ramp_end if ramp_end is not None else current
        I[:] = np.linspace(ramp_start, end, n_steps)
    elif protocol == "pulse":
        period = max(n_steps // 5, 10)
        on_dur = max(period // 5, 2)
        for start in range(0, min(n_steps, 5 * period), period):
            I[start : start + on_dur] = current
    elif protocol == "sine":
        return _sine_current_trace(
            np.arange(n_steps),
            current=current,
            dt=dt,
            frequency_hz=frequency_hz,
            bias=bias,
            model=model,
        )
    else:
        raise ModelInputError(
            model=model,
            field="protocol",
            reason=f"unsupported protocol {protocol!r}; expected one of {SUPPORTED_PROTOCOLS}",
        )
    return I


# Public name of the injection-protocol builder so comparison runs feed the
# same samples the playground run itself receives.
current_trace = _make_current_trace


def _run_failure(step: int, dt: float, exc: BaseException) -> Exception:
    """Build the structured numerical-failure error for an equation run.

    The error class lives in :mod:`sc_neurocore.studio.model_run_contract`,
    which imports the protocol builder above; the import is deferred to the
    failure path to keep the module graph acyclic.
    """
    from sc_neurocore.studio.model_run_contract import ModelSimulationFailure

    authored = isinstance(exc, (StateObservationError, EquationStateFailure, EquationRefusal))
    diagnostic = str(exc) if authored else "equation step could not produce a finite result"
    return ModelSimulationFailure(
        model=ODE_MODEL_NAME,
        backend="python",
        step=step,
        time_ms=step * dt,
        diagnostic=diagnostic,
    )


def simulate(
    equations: list[str],
    threshold: str | None = None,
    reset: str | None = None,
    params: dict[str, float] | None = None,
    init: dict[str, float] | None = None,
    dt: float = 0.1,
    duration: float = 100.0,
    current: float = 0.0,
    protocol: str = "constant",
    frequency_hz: float = 10.0,
    seed: int | None = None,
    max_steps: int = MAX_STEPS,
    bias: float = 0.0,
    *,
    legacy_clock: bool = False,
    detection: EventDetection = DEFAULT_EVENT_DETECTION,
) -> dict[str, Any]:
    """Run an equation-neuron simulation and return its complete raw result.

    Parameters
    ----------
    equations : list[str]
        Differential equations or map updates, one per state variable.
    threshold : str | None, default=None
        Spike condition evaluated after each update.
    reset : str | None, default=None
        Assignments to run after a spike.
    params : dict[str, float] | None, default=None
        Parameter values in the equations.
    init : dict[str, float] | None, default=None
        Initial values of the state variables.
    dt : float, default=0.1
        Positive time step in milliseconds.
    duration : float, default=100.0
        Requested length in milliseconds. The rate uses the time
        covered by the complete steps that actually ran.
    current : float, default=0.0
        Drive level or amplitude.
    protocol : str, default="constant"
        Injection waveform. The pulse protocol delivers at most five pulses.
    frequency_hz : float, default=10.0
        Frequency of a sinusoidal drive.
    seed : int | None, default=None
        Key of the counter-based draws: ``rand()``, ``randn()``, ``poisson()``
        and the diffusion noise ``xi`` (the normal draw of its reserved call
        site over ``sqrt(dt)``). ``None`` keys them with the default seed; the
        experiment contract always passes a seed for a stochastic playground
        run and rejects one for equations that draw nothing.
    max_steps : int, default=MAX_STEPS
        Limit on complete steps. This function caps the run. Studio
        refuses longer synchronous requests before calling it.
    bias : float, default=0.0
        Centre of a sine wave. Use zero for every other protocol.
    legacy_clock : bool, default=False
        Restore the sampling convention of a sealed v1 or v2 replay only.
    detection : EventDetection, default=DEFAULT_EVENT_DETECTION
        Whether every step on which the condition holds is a spike, or only one
        on which it holds and did not before. The two differ without a reset.

    Returns
    -------
    dict[str, Any]
        The display projection (``time``, ``states``, ``current_trace``),
        spikes and statistics, the ``observation`` clock, the ``state_layout``
        (source ``equations``), exact ``initial_state`` and ``final_state``
        snapshots, the full-resolution ``raw`` block and the ``display``
        sample-index map.

    Raises
    ------
    ValueError
        When the step limit or the timebase is invalid, the duration yields
        no complete step or the equations are invalid.
    _run_failure
        If a step fails; it names the time of the step.

    Notes
    -----
    A called function raises ``ModelInputError`` when the requested waveform is invalid or the
    observation interval cannot express its measured firing rate.

    A called function raises ``ModelSimulationFailure`` when a step raises or a state variable
    becomes non-finite (reported with the step index and the time that step started, never as a NaN
    trace).
    """
    max_steps = _step_limit(max_steps)
    if not math.isfinite(duration) or not math.isfinite(dt) or dt <= 0.0:
        raise ValueError("duration and dt must be finite and dt positive")
    n_steps = _requested_steps(duration, dt, legacy_clock=legacy_clock)
    if n_steps > max_steps:
        n_steps = max_steps
    if n_steps < 1:
        raise ValueError(f"Duration {duration} with dt {dt} yields < 1 step")

    init = names_as_read(dict(init), "state") if init else None
    neuron = from_equations(
        *equations,
        threshold=threshold,
        reset=reset if reset else None,
        params=dict(params) if params else None,
        init=init,
        dt=dt,
        rng_seed=seed if seed is not None else DEFAULT_LFSR16_SEED,
        detection=detection,
    )

    var_names = list(neuron.state.keys())
    layout = observe_layout(
        neuron.state,
        "equations",
        "",
        equation_state(var_names, init),
        n_steps=n_steps,
        element_budget=RAW_ELEMENT_BUDGET,
    )
    # All state reads share one error boundary. Before the first update the
    # clock is at zero, and the last update owns the final snapshot.
    t = 0
    try:
        initial_state = snapshot(neuron.state, layout)
        traces = {v.name: np.empty(n_steps, dtype=np.float64) for v in layout.scalars}
        spike_indices: list[int] = []
        I_trace = _make_current_trace(
            protocol, current, n_steps, dt=dt, frequency_hz=frequency_hz, bias=bias
        )
        for t in range(n_steps):
            try:
                spike = neuron.step(I=float(I_trace[t]))
            except (ArithmeticError, ValueError, TypeError) as exc:
                raise _run_failure(t, dt, exc) from exc
            for variable in layout.scalars:
                traces[variable.name][t] = read_variable(neuron.state, variable)
            if spike:
                spike_indices.append(t)
        final_state = snapshot(neuron.state, layout)
    except StateObservationError as exc:
        raise _run_failure(t, dt, exc) from exc
    stats = _spike_stats(spike_indices, dt, n_steps)
    return custody_payload(
        dt=dt,
        n_steps=n_steps,
        layout=layout,
        initial_state=initial_state,
        final_state=final_state,
        scalar_traces=traces,
        vector_traces={},
        vector_omitted=(),
        drive=I_trace,
        spikes=spike_indices,
        stats=stats,
        max_points=MAX_PLOT_POINTS,
    )


def fi_curve(
    equations: list[str],
    threshold: str | None = None,
    reset: str | None = None,
    params: dict[str, float] | None = None,
    init: dict[str, float] | None = None,
    dt: float = 0.1,
    duration: float = 200.0,
    i_min: float = 0.0,
    i_max: float = 50.0,
    i_steps: int = 20,
) -> dict[str, Any]:
    """Sweep current and compute firing rate at each level."""
    currents = np.linspace(i_min, i_max, i_steps).tolist()
    rates: list[float] = []
    for I_val in currents:
        result = simulate(
            equations=equations,
            threshold=threshold,
            reset=reset,
            params=params,
            init=init,
            dt=dt,
            duration=duration,
            current=I_val,
            protocol="constant",
        )
        rates.append(result["stats"]["rate_hz"])
    return {"currents": currents, "rates": rates}


__all__ = [
    "MAX_PLOT_POINTS",
    "MAX_STEPS",
    "ODE_MODEL_NAME",
    "current_trace",
    "fi_curve",
    "simulate",
    "spike_statistics",
]
