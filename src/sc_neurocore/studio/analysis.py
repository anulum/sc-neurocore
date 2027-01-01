# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Research analysis functions for Studio

"""Parameter sweeps and response curves over Studio simulation runs.

Every function returns its numbers next to a
:class:`~sc_neurocore.studio.analysis_contract.MetricContract` stating the
definition, units, applicability and limits of what was computed. Where a
metric is undefined at a point (no spikes to normalise by, a zero parameter
under a relative perturbation, too few samples for an attractor) the point is
reported as undefined with its reason rather than as a zero.

The nullcline and precision analyses live in their own modules
(:mod:`sc_neurocore.studio.nullclines`,
:mod:`sc_neurocore.studio.precision_compare`) and are re-exported here.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from sc_neurocore.refusals import AuthoredRefusal
from sc_neurocore.studio.analysis_contract import (
    DomainStatus,
    MODEL_DEFINED_UNIT,
    MetricContract,
    attach_contract,
)
from sc_neurocore.studio.frequency_response import (
    FREQUENCY_RESPONSE_DEPTH,
    FREQUENCY_RESPONSE_MIN_CYCLES,
    frequency_response,
)
from sc_neurocore.studio.model_run_contract import ModelInputError, ModelSimulationFailure
from sc_neurocore.studio.nullclines import nullclines_2d
from sc_neurocore.studio.precision_compare import precision_compare
from sc_neurocore.studio.simulation import ODE_MODEL_NAME
from sc_neurocore.studio.trace_projection import full_state_traces

SENSITIVITY_PERTURBATION = 0.1
ATTRACTOR_MIN_SAMPLES = 10
ATTRACTOR_EXTREMA_KEPT = 20
ATTRACTOR_DECIMALS = 2

RATE_DEFINITION = (
    "spike count divided by the simulated duration (Hz, time step in ms); the "
    "transient from the initial state is included, no settling window is discarded"
)


def _rate_units() -> dict[str, str]:
    return {"rates": "Hz", "currents": MODEL_DEFINED_UNIT, "current": MODEL_DEFINED_UNIT}


def fi_curve_sweep(
    simulate_fn: Callable[..., dict[str, Any]],
    i_min: float,
    i_max: float,
    i_steps: int,
) -> dict[str, Any]:
    """Sweep a constant current and report the firing rate at each level.

    Parameters
    ----------
    simulate_fn : Callable[..., dict[str, Any]]
        Callable accepting ``current=`` and returning a run result with
        ``stats.rate_hz``.
    i_min : float
        Lowest current, which is part of the sweep.
    i_max : float
        Highest current, which is part of the sweep.
    i_steps : int
        Number of currents.

    Returns
    -------
    dict[str, Any]
        ``currents``, ``rates`` and the metric contract.
    """
    currents = np.linspace(i_min, i_max, i_steps).tolist()
    rates = [float(simulate_fn(current=float(level))["stats"]["rate_hz"]) for level in currents]
    payload: dict[str, Any] = {"currents": currents, "rates": rates}
    return attach_contract(
        payload,
        MetricContract(
            kind="fi-curve",
            definition=RATE_DEFINITION,
            units=_rate_units(),
            applicability=(
                "constant-current protocol; each level starts from the same initial state",
            ),
            limitations=(
                "rate resolution is one spike per simulated duration",
                "a rate of 0 is a measured absence of spikes within the duration, not a "
                "statement about the rheobase",
            ),
        ),
    )


def _drive_fields(base_config: dict[str, Any]) -> dict[str, Any]:
    """Report the drive a sweep ran under, as its result states it.

    Returns ``protocol`` and, for a sine, its ``frequency_hz``, so a sweep's
    result states the stimulus behind every point rather than leaving it to
    the request.
    """
    protocol = str(base_config.get("protocol", "constant"))
    fields: dict[str, Any] = {"protocol": protocol}
    if protocol == "sine":
        fields["frequency_hz"] = float(base_config.get("frequency_hz", 10.0))
    return fields


def _analysed_variable(
    traces: dict[str, list[float]], variable: str | None, base_config: dict[str, Any]
) -> str:
    """Return the variable to analyse, or refuse a run that has no trace of it."""
    if variable is None and traces:
        return next(iter(traces))
    if variable is not None and variable in traces:
        return variable
    raise ModelInputError(
        model=base_config.get("model_name") or ODE_MODEL_NAME,
        field="variable",
        reason=(
            f"{variable!r} is not a state trace of this run, which records {', '.join(traces)}"
            if traces
            else "this model records no scalar state, so there is no trace to analyse"
        ),
    )


def bifurcation_sweep(
    simulate_fn: Callable[..., dict[str, Any]],
    base_config: dict[str, Any],
    param_name: str,
    param_min: float,
    param_max: float,
    n_values: int = 30,
    *,
    variable: str | None = None,
) -> dict[str, Any]:
    """Sweep one parameter and record the late-run extrema of one state trace.

    This is a numerical extrema sweep under the configured drive, not a
    bifurcation continuation: no equilibrium branch is followed and no
    stability is computed. At each parameter value the second half of the
    trace is inspected; its local maxima and minima (up to
    :data:`ATTRACTOR_EXTREMA_KEPT` of each, rounded to
    :data:`ATTRACTOR_DECIMALS`) are reported as the attractor sample. A
    trace without extrema reports its mean as a single fixed-point sample; a
    trace with fewer than :data:`ATTRACTOR_MIN_SAMPLES` late samples is
    reported as insufficient.

    Parameters
    ----------
    simulate_fn : Callable[..., dict[str, Any]]
        Callable accepting ``params=`` (and the other base-config keys) and
        returning a run result with raw traces.
    base_config : dict[str, Any]
        Run configuration shared by every sweep point (``protocol`` is
        reported).
    param_name : str
        Name of the swept parameter.
    param_min : float
        Its lowest value, which is part of the sweep.
    param_max : float
        Its highest value, which is part of the sweep.
    n_values : int, default=30
        Number of values.
    variable : str | None, default=None
        State variable analysed; the first raw trace when ``None``.

    Returns
    -------
    dict[str, Any]
        ``param_name``, ``param_values``, ``attractors`` (one list per
        value), ``attractor_kinds`` (``extrema`` / ``fixed_point`` /
        ``insufficient_samples``), ``variable``, ``protocol`` and the
        metric contract.

    Notes
    -----
    A called function raises ``ModelInputError`` when no run of the sweep records ``variable``, or
    any scalar state.
    """
    param_values = np.linspace(param_min, param_max, n_values).tolist()
    attractors: list[list[float]] = []
    kinds: list[str] = []
    analysed: str | None = variable

    for value in param_values:
        cfg = dict(base_config)
        params = dict(cfg.get("params") or {})
        params[param_name] = value
        cfg["params"] = params

        result = simulate_fn(**cfg)
        traces = full_state_traces(result)
        analysed = _analysed_variable(traces, analysed, base_config)
        trace = traces[analysed]
        half = trace[len(trace) // 2 :]
        if len(half) < ATTRACTOR_MIN_SAMPLES:
            attractors.append([])
            kinds.append("insufficient_samples")
            continue
        arr = np.array(half, dtype=np.float64)
        diffs = np.diff(np.sign(np.diff(arr)))
        maxima = arr[1:-1][diffs < 0]
        minima = arr[1:-1][diffs > 0]
        extrema = sorted(
            set(
                [round(float(x), ATTRACTOR_DECIMALS) for x in maxima[-ATTRACTOR_EXTREMA_KEPT:]]
                + [round(float(x), ATTRACTOR_DECIMALS) for x in minima[-ATTRACTOR_EXTREMA_KEPT:]]
            )
        )
        if extrema:
            attractors.append(extrema)
            kinds.append("extrema")
        else:
            attractors.append([round(float(np.mean(arr)), ATTRACTOR_DECIMALS)])
            kinds.append("fixed_point")

    payload: dict[str, Any] = {
        "param_name": param_name,
        "param_values": param_values,
        "attractors": attractors,
        "attractor_kinds": kinds,
        "variable": analysed,
        **_drive_fields(base_config),
    }
    return attach_contract(
        payload,
        MetricContract(
            kind="numerical-extrema-sweep",
            definition=(
                "local maxima and minima of the analysed state trace over the second half "
                f"of each run (last {ATTRACTOR_EXTREMA_KEPT} of each, rounded to "
                f"{ATTRACTOR_DECIMALS} decimals); a trace without extrema reports its mean"
            ),
            units={"param_values": MODEL_DEFINED_UNIT, "attractors": MODEL_DEFINED_UNIT},
            applicability=(
                f"drive protocol {payload['protocol']!r}; the extrema reflect the driven response, "
                "not an autonomous attractor",
                "each run restarts from the same initial state",
            ),
            limitations=(
                "not a bifurcation continuation: no branch following, no stability, no "
                "detection of bifurcation points",
                "the transient is assumed to end within the first half of the run",
            ),
        ),
    )


def sensitivity_analysis(
    simulate_fn: Callable[..., dict[str, Any]],
    base_config: dict[str, Any],
    param_names: Sequence[str],
    perturbation: float = SENSITIVITY_PERTURBATION,
) -> dict[str, Any]:
    """Rate elasticity of each parameter under a symmetric relative perturbation.

    The elasticity is ``|rate(p + δ) − rate(p − δ)| / (2 δ) · |p| / rate(p)``
    with ``δ = perturbation · |p|``. It is undefined (reported as ``null``
    with a reason) when the base rate is zero or when the parameter is zero,
    because a relative perturbation of zero is no perturbation.

    Parameters
    ----------
    simulate_fn : Callable[..., dict[str, Any]]
        Callable accepting ``params=`` and returning a run result with
        ``stats.rate_hz``.
    base_config : dict[str, Any]
        Run configuration; ``params`` holds the base values.
    param_names : Sequence[str]
        Parameters to perturb.
    perturbation : float, default=SENSITIVITY_PERTURBATION
        Relative perturbation of each parameter.

    Returns
    -------
    dict[str, Any]
        ``base_rate``, ``sensitivities`` (sorted, undefined last) and the
        metric contract; each row carries ``sensitivity`` (or ``null``),
        ``reason`` when undefined, ``rate_minus`` / ``rate_plus`` when
        computed.
    """
    base_result = simulate_fn(**base_config)
    base_rate = float(base_result["stats"]["rate_hz"])
    sensitivities: list[dict[str, Any]] = []
    undefined = 0

    for name in param_names:
        params = dict(base_config.get("params") or {})
        base_val = float(params.get(name, 0.0))
        if base_val == 0.0:
            sensitivities.append(
                {
                    "param": name,
                    "sensitivity": None,
                    "base_rate": base_rate,
                    "reason": "relative perturbation of a zero parameter is no perturbation",
                }
            )
            undefined += 1
            continue

        delta = abs(base_val) * perturbation
        rates: list[float] = []
        for sign in (-1.0, 1.0):
            cfg = dict(base_config)
            perturbed = dict(params)
            perturbed[name] = base_val + sign * delta
            cfg["params"] = perturbed
            rates.append(float(simulate_fn(**cfg)["stats"]["rate_hz"]))
        row: dict[str, Any] = {
            "param": name,
            "base_rate": base_rate,
            "rate_minus": rates[0],
            "rate_plus": rates[1],
        }
        if base_rate <= 0.0:
            row["sensitivity"] = None
            row["reason"] = "no spikes at the base configuration; the elasticity is undefined"
            undefined += 1
        else:
            derivative = (rates[1] - rates[0]) / (2.0 * delta)
            row["sensitivity"] = round(abs(derivative) * abs(base_val) / base_rate, 4)
        sensitivities.append(row)

    sensitivities.sort(key=lambda row: (row["sensitivity"] is None, -(row["sensitivity"] or 0.0)))
    defined = len(sensitivities) - undefined
    domain: DomainStatus
    if not sensitivities or defined == len(sensitivities):
        domain = "complete"
    elif defined == 0:
        domain = "empty"
    else:
        domain = "partial"
    payload: dict[str, Any] = {"base_rate": base_rate, "sensitivities": sensitivities}
    return attach_contract(
        payload,
        MetricContract(
            kind="rate-elasticity",
            definition=(
                "|rate(p+δ) − rate(p−δ)| / (2δ) · |p| / rate(p) with δ = "
                f"{perturbation} · |p| (dimensionless central-difference elasticity of "
                "the firing rate)"
            ),
            units={
                "sensitivity": "dimensionless",
                "base_rate": "Hz",
                "rate_minus": "Hz",
                "rate_plus": "Hz",
            },
            applicability=(
                "base configuration with a non-zero firing rate and non-zero parameter values",
                "rates follow the f-I definition (transient included)",
            ),
            limitations=(
                "a finite-difference estimate at one perturbation size; a rate that is "
                "piecewise constant in the parameter yields 0 or a jump, not a derivative",
            ),
            domain=domain,
            domain_detail={"undefined": undefined, "total": len(sensitivities)},
        ),
    )


HeatmapProgress = Callable[[int, int], None]
_HEATMAP_FAILURE_SAMPLE_LIMIT = 8


class HeatmapRefused(AuthoredRefusal):
    """Report an invalid grid or incomplete firing-rate map with bounded detail.

    Parameters
    ----------
    message : str
        The message that was written for the caller.
    **detail : object
        The fields that the answer may show.
    """

    def __init__(self, message: str, **detail: object) -> None:
        super().__init__(message)
        self.detail = detail

    def to_public_detail(self) -> dict[str, object]:
        """Return a transport-independent explanation without raw exception text."""
        return {"error": "heatmap_refused", "reason": str(self), **self.detail}


def heatmap_axes(
    param_x: str,
    x_min: float,
    x_max: float,
    x_steps: int,
    param_y: str,
    y_min: float,
    y_max: float,
    y_steps: int,
) -> tuple[list[float], list[float]]:
    """Return the values of both axes of a heatmap.

    Parameters
    ----------
    param_x : str
        Parameter of the x axis.
    x_min : float
        First value of the x axis.
    x_max : float
        Last value of the x axis.
    x_steps : int
        Number of values of the x axis.
    param_y : str
        Parameter of the y axis.
    y_min : float
        First value of the y axis.
    y_max : float
        Last value of the y axis.
    y_steps : int
        Number of values of the y axis.

    Returns
    -------
    tuple[list[float], list[float]]
        The values of the x axis and of the y axis.

    Raises
    ------
    HeatmapRefused
        The axes sweep one parameter, or an axis is empty or not finite.
    """
    if not param_x or not param_y or param_x == param_y:
        raise HeatmapRefused("Choose two distinct heatmap parameters.")
    if x_steps < 1 or y_steps < 1:
        raise HeatmapRefused("Each heatmap axis needs at least one point.")
    with np.errstate(invalid="ignore", over="ignore"):
        x_vals: list[float] = np.linspace(x_min, x_max, x_steps).tolist()
        y_vals: list[float] = np.linspace(y_min, y_max, y_steps).tolist()
    if not all(math.isfinite(value) for value in (x_min, x_max, y_min, y_max, *x_vals, *y_vals)):
        raise HeatmapRefused("Heatmap axes must contain only finite values.")
    return x_vals, y_vals


def heatmap_diagonal(
    simulate_fn: Callable[..., dict[str, Any]],
    base_config: dict[str, Any],
    param_x: str,
    x_min: float,
    x_max: float,
    x_steps: int,
    param_y: str,
    y_min: float,
    y_max: float,
    y_steps: int,
) -> dict[str, Any]:
    """Run every value of both axes of a heatmap once, and pass on the first refusal.

    A grid is refused as a whole when one point is, so these runs find a value that no
    grid can hold with as many runs as the longer axis has values.

    Parameters
    ----------
    simulate_fn : Callable[..., dict[str, Any]]
        Runs one point from the configuration and its ``params``.
    base_config : dict[str, Any]
        Run configuration shared by every point.
    param_x : str
        Parameter of the x axis.
    x_min : float
        First value of the x axis.
    x_max : float
        Last value of the x axis.
    x_steps : int
        Number of values of the x axis.
    param_y : str
        Parameter of the y axis.
    y_min : float
        First value of the y axis.
    y_max : float
        Last value of the y axis.
    y_steps : int
        Number of values of the y axis.

    Returns
    -------
    dict[str, Any]
        The number of runs, ``points``.
    """
    x_vals, y_vals = heatmap_axes(param_x, x_min, x_max, x_steps, param_y, y_min, y_max, y_steps)
    points = max(x_steps, y_steps)
    for index in range(points):
        params = {
            **(base_config.get("params") or {}),
            param_x: x_vals[min(index, x_steps - 1)],
            param_y: y_vals[min(index, y_steps - 1)],
        }
        simulate_fn(**{**base_config, "params": params})
    return {"points": points}


def heatmap_2d(
    simulate_fn: Callable[..., dict[str, Any]],
    base_config: dict[str, Any],
    param_x: str,
    x_min: float,
    x_max: float,
    x_steps: int,
    param_y: str,
    y_min: float,
    y_max: float,
    y_steps: int,
    *,
    progress: HeatmapProgress | None = None,
) -> dict[str, Any]:
    """Measure rates indexed by y row and x column under the selected drive.

    Progress receives the number of completed points and the grid size before
    each simulation. A caller can cancel by raising from that callback. A grid
    with any refused or failed observation is rejected without a rate matrix.
    """
    x_vals, y_vals = heatmap_axes(param_x, x_min, x_max, x_steps, param_y, y_min, y_max, y_steps)
    params = base_config.get("params") or {}
    rates: list[list[float]] = []
    failures: list[dict[str, object]] = []
    failed_count = 0
    total = x_steps * y_steps
    for j, yv in enumerate(y_vals):
        row: list[float] = []
        for i, xv in enumerate(x_vals):
            if progress is not None:
                progress(j * x_steps + i, total)
            try:
                result = simulate_fn(
                    **{**base_config, "params": {**params, param_x: xv, param_y: yv}}
                )
                rate = float(result["stats"]["rate_hz"])
                if not math.isfinite(rate) or rate < 0:
                    raise RuntimeError("Simulator returned an invalid firing rate")
                row.append(rate)
            except (ModelInputError, ModelSimulationFailure) as exc:
                failed_count += 1
                if len(failures) < _HEATMAP_FAILURE_SAMPLE_LIMIT:
                    failures.append(
                        {
                            "grid_index": [j, i],
                            "param_x_value": xv,
                            "param_y_value": yv,
                            "reason": str(exc)
                            if isinstance(exc, ModelInputError)
                            else exc.diagnostic,
                        }
                    )
        rates.append(row)

    if failed_count:
        raise HeatmapRefused(
            f"Heatmap sweep failed for {failed_count}/{total} points.",
            failed_points=failed_count,
            total_points=total,
            failure_rate=failed_count / total,
            failures=failures,
        )

    payload: dict[str, Any] = {
        "param_x": param_x,
        "x_values": x_vals,
        "param_y": param_y,
        "y_values": y_vals,
        "rates": rates,
        "rate_min": min(map(min, rates)),
        "rate_max": max(map(max, rates)),
        "failed_points": 0,
        "total_points": total,
        "failure_rate": 0.0,
        **_drive_fields(base_config),
    }
    if "current" in base_config:
        payload["current"] = base_config["current"]
    return attach_contract(
        payload,
        MetricContract(
            kind="rate-map",
            definition=RATE_DEFINITION,
            units={"rates": "Hz", "x_values": MODEL_DEFINED_UNIT, "y_values": MODEL_DEFINED_UNIT},
            applicability=(
                f"drive protocol {base_config.get('protocol', 'constant')!r}; each grid "
                "point restarts from the same initial state",
            ),
            limitations=("rate resolution is one spike per simulated duration",),
        ),
    )


def _mean_of_windows(windows: np.ndarray[Any, np.dtype[np.float64]]) -> np.ndarray[Any, Any]:
    """Average the windows sample by sample, finite wherever every sample is.

    Large samples can sum past the largest number although their mean does not. Such a
    position is averaged after division by a power of two no smaller than the number of
    windows, and held to the range of its samples, which rounding could leave. Every other
    position keeps the plain mean, and a sample that is not finite still shows in it.

    Parameters
    ----------
    windows : np.ndarray[Any, np.dtype[np.float64]]
        One window per row, all of one length.

    Returns
    -------
    np.ndarray[Any, Any]
        The mean of each column.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        mean = np.mean(windows, axis=0)
        lost = ~np.isfinite(mean)
        if lost.any():
            samples = windows[:, lost]
            scale = 2.0 ** int(len(samples) - 1).bit_length()
            scaled = np.mean(samples / scale, axis=0) * scale
            mean[lost] = np.clip(scaled, samples.min(axis=0), samples.max(axis=0))
    return np.asarray(mean)


def spike_triggered_average(
    time: Sequence[float],
    voltage: Sequence[float],
    spikes: Sequence[int],
    dt: float,
    window_ms: float = 20.0,
) -> dict[str, Any]:
    """Average the trace in a symmetric window around every spike that has a whole one.

    Each side of the window is half of ``window_ms`` in whole steps, at least one step and
    at most a quarter of the run. A run of fewer than four samples has no room for a window.
    The window of a spike holds the samples before it on one side, and the spike's own sample
    with those after it on the other. A window that would leave the trace is left out, not
    padded. Two whole windows are needed; fewer give no average but a reason.

    The average of finite samples is finite, also where their sum is not.

    Parameters
    ----------
    time : Sequence[float]
        Time stamps of the trace. They are not read: ``dt`` states the clock.
    voltage : Sequence[float]
        The trace, one sample for each step.
    spikes : Sequence[int]
        Steps at which the run spiked.
    dt : float
        Length of a step in milliseconds.
    window_ms : float, default=20.0
        Requested width of the whole window in milliseconds.

    Returns
    -------
    dict[str, Any]
        ``average`` over ``time_ms`` relative to the spike, both empty without an average;
        ``n_spikes`` averaged and ``n_left_out`` without a whole window;
        ``requested_half_window_ms`` and ``half_window_ms``, the side asked for and the one
        used; ``reason``, a sentence when there is no average, otherwise ``None``; and the
        ``contract``.

    Raises
    ------
    ValueError
        ``dt`` or ``window_ms`` is not finite and positive.
    """
    if not all(math.isfinite(value) and value > 0 for value in (dt, window_ms)):
        raise ValueError("dt and window_ms must be finite and positive")
    trace = np.asarray(voltage, dtype=np.float64)
    requested = window_ms / 2
    quarter = len(trace) // 4
    # A step such as 0.1 + 0.1 is a little too long to divide the window without the margin.
    side = min(max(math.floor(min(requested / dt + 1e-9, quarter)), 1), quarter)
    whole = [spike for spike in spikes if side and side <= spike <= len(trace) - side]
    left_out = len(spikes) - len(whole)

    average: list[float] = []
    time_ms: list[float] = []
    reason = None
    domain: DomainStatus = "empty"
    if len(whole) < 2:
        reason = (
            f"The run has {_counted(len(spikes), 'spike')}, {len(whole)} with a whole window of"
            f" ±{side * dt:.6g} ms. An average needs two."
            if side
            else f"A run of {_counted(len(trace), 'step')} has no room for a window."
        )
    else:
        windows = np.stack([trace[spike - side : spike + side] for spike in whole])
        average = _mean_of_windows(windows).tolist()
        time_ms = (np.arange(-side, side) * dt).tolist()
        domain = "partial" if left_out else "complete"
    payload: dict[str, Any] = {
        "time_ms": time_ms,
        "average": average,
        "n_spikes": len(whole),
        "n_left_out": left_out,
        "requested_half_window_ms": requested,
        "half_window_ms": side * dt,
        "reason": reason,
    }
    contract = MetricContract(
        kind="spike-triggered-average",
        definition=(
            f"mean of the trace over ±{side * dt:.6g} ms around each spike whose window lies"
            " inside the trace"
        ),
        units={
            "time_ms": "ms",
            "average": MODEL_DEFINED_UNIT,
            "requested_half_window_ms": "ms",
            "half_window_ms": "ms",
        },
        applicability=("at least two spikes with whole windows",),
        limitations=(
            "spikes near the trace edges are left out, not padded",
            "each side of the window is at most a quarter of the run",
        ),
        domain=domain,
        domain_detail={"spikes": len(spikes), "windows_used": len(whole)},
    )
    return attach_contract(payload, contract)


def _counted(number: int, noun: str) -> str:
    return f"{number} {noun}" if number == 1 else f"{number} {noun}s"


__all__ = [
    "ATTRACTOR_DECIMALS",
    "ATTRACTOR_EXTREMA_KEPT",
    "ATTRACTOR_MIN_SAMPLES",
    "FREQUENCY_RESPONSE_DEPTH",
    "FREQUENCY_RESPONSE_MIN_CYCLES",
    "RATE_DEFINITION",
    "SENSITIVITY_PERTURBATION",
    "bifurcation_sweep",
    "fi_curve_sweep",
    "frequency_response",
    "heatmap_2d",
    "heatmap_axes",
    "heatmap_diagonal",
    "nullclines_2d",
    "precision_compare",
    "sensitivity_analysis",
    "spike_triggered_average",
]
