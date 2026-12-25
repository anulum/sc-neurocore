# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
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


def _spike_stats(
    spike_indices: list[int], dt: float, n_steps: int, *, model: str = ODE_MODEL_NAME
) -> dict[str, Any]:
    """Compute spike statistics or refuse an interval that cannot express its event rate."""
    duration_s = n_steps * dt / 1000.0
    rate = len(spike_indices) / duration_s if duration_s > 0 else 0.0
    if spike_indices and (duration_s <= 0 or not math.isfinite(rate)):
        from sc_neurocore.studio.model_run_contract import ModelInputError

        raise ModelInputError(
            model=model,
            field="duration",
            reason="the observation interval is too short for a finite firing rate",
        )
    if len(spike_indices) < 2:
        return {
            "rate_hz": round(rate, 2),
            "isi_mean_ms": None,
            "isi_cv": None,
            "isi_histogram": None,
        }
    intervals = np.diff(spike_indices).astype(float)
    mean_steps = float(np.mean(intervals))
    isi_cv = float(np.std(intervals)) / mean_steps if mean_steps > 0.0 else 0.0
    counts, edges = _isi_histogram(intervals, dt)
    return {
        "rate_hz": round(rate, 2),
        "isi_mean_ms": round(mean_steps * dt, 3),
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

    ``bias`` is the constant level a sine oscillates about,
    ``I(t) = bias + current · sin(2π f t)``; the other protocols take none. The model
    identity accompanies any sampled drive refusal.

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
        for start in range(0, n_steps, period):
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
) -> dict[str, Any]:
    """Run an equation-neuron simulation and return its complete raw result.

    Parameters
    ----------
    equations : list[str]
        Differential equations or map updates, one per state variable.
    threshold, reset : str or None
        Spike condition and reset assignments.
    params, init : dict or None
        Parameter values and initial state.
    dt, duration : float
        Step in milliseconds and requested run length; capped at
        ``max_steps`` steps (:data:`MAX_STEPS` by default; the experiment
        contract refuses a longer synchronous run instead of shortening it).
    max_steps : int
        Positive integer limit on the number of complete steps.
    current, protocol, frequency_hz : float, str, float
        Injection protocol.
    legacy_clock : bool
        Restore the sampling convention of a sealed v1 or v2 replay only.
    bias : float
        Level a sine oscillates about; zero, and refused for any other
        protocol, unless given.
    seed : int or None
        Key of the counter-based draws: ``rand()``, ``randn()``, ``poisson()``
        and the diffusion noise ``xi`` (the normal draw of its reserved call
        site over ``sqrt(dt)``). ``None`` keys them with the default seed; the
        experiment contract always passes a seed for a stochastic playground
        run and rejects one for equations that draw nothing.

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
    ModelInputError
        When the requested waveform is invalid or the observation interval
        cannot express its measured firing rate.
    ModelSimulationFailure
        When a step raises or a state variable becomes non-finite (reported
        with the step index and the time that step started, never as a NaN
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
