# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Automatic neuron model fitting engine

"""Fit neuron voltage recordings with deterministic bounded parameter search.

Continuous constructor parameters are searched within one quarter to four times
nonzero defaults; zero defaults use [-1, 1]. Dynamic state, timestep, noise and
discrete controls are not optimised. These numerical search bounds are not
physiological priors or a guarantee of unique parameter identification.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import inspect
from numbers import Real
from typing import Any
import warnings

import numpy as np
from scipy.optimize import least_squares, minimize

from .features import extract_features


@dataclass
class FittedModel:
    """Result of fitting one model to experimental data."""

    model_name: str
    model_class: type[Any]
    params: dict[str, Any]
    rmse: float
    feature_error: float
    combined_score: float
    simulated_voltage: np.ndarray[Any, Any]
    target_features: dict[str, Any] = field(repr=False, default_factory=dict)
    model_features: dict[str, Any] = field(repr=False, default_factory=dict)


# Models that a fit without named candidates tries. Each has a voltage `v` to compare with a
# recording; a phase or a dimensionless state is not one.
_FITTABLE_MODELS = [
    "StochasticLIFNeuron",
    "HodgkinHuxleyNeuron",
    "Izhikevich2007Neuron",
    "AdExNeuron",
    "FitzHughNagumoNeuron",
    "MorrisLecarNeuron",
    "LapicqueNeuron",
    "QuadraticIFNeuron",
    "ExpIFNeuron",
    "AlphaNeuron",
]

_STATE_PARAMETERS = frozenset(
    {
        "v",
        "u",
        "w",
        "x",
        "y",
        "z",
        "m",
        "h",
        "n",
        "theta",
        "v0",
        "i_exc",
        "i_inh",
        "a_exc",
        "a_inh",
        "refractory_remaining",
        "dt",
        "noise_std",
    }
)


def _get_model_class(name: str) -> type[Any]:
    """Return the neuron model of a name; one that no model has is a ``ValueError``."""
    from sc_neurocore.neurons import models as registry

    member = getattr(registry, name, None)
    if not isinstance(member, type):
        raise ValueError("no neuron model has this name")
    return member


def _real_trace(values: np.ndarray[Any, Any], name: str) -> np.ndarray[Any, Any]:
    raw = np.asarray(values)
    if raw.ndim != 1 or raw.size == 0 or raw.dtype.kind not in "biuf":
        raise ValueError(f"{name} must be a nonempty one-dimensional real trace")
    trace = np.asarray(raw, dtype=np.float64)
    if not np.all(np.isfinite(trace)):
        raise ValueError(f"{name} must contain only finite values")
    return trace


def _require_time_step(dt: float) -> None:
    """Refuse a time step that is not a finite positive number."""
    if isinstance(dt, bool) or not isinstance(dt, Real) or not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be finite and positive")


def _simulate(
    model_class: type[Any], params: dict[str, Any], current: np.ndarray[Any, Any], dt: float
) -> np.ndarray[Any, Any]:
    """Run a complete model trace, propagating construction or simulation errors."""
    current = _real_trace(current, "current")
    _require_time_step(dt)
    neuron = model_class(**params)
    if not hasattr(neuron, "v"):
        raise ValueError("model must expose an observable voltage v")
    if hasattr(neuron, "dt"):
        neuron.dt = dt
    voltages = np.empty(len(current), dtype=np.float64)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for index, value in enumerate(current):
            neuron.step(float(value))
            voltage = float(neuron.v)
            if not np.isfinite(voltage):
                raise ValueError("model produced a non-finite voltage")
            voltages[index] = voltage
    return voltages


def _cost_rmse(voltage_target: np.ndarray[Any, Any], voltage_model: np.ndarray[Any, Any]) -> float:
    """Root mean squared error between two voltage traces."""
    n = min(len(voltage_target), len(voltage_model))
    diff = voltage_target[:n] - voltage_model[:n]
    return float(np.sqrt(np.mean(diff**2)))


def _cost_features(target_feats: dict[str, Any], model_feats: dict[str, Any]) -> float:
    """Feature-based cost: compare spike count, rate, ISI statistics."""
    errors = []
    sc_t = target_feats["spike_count"]
    sc_m = model_feats["spike_count"]
    if sc_t > 0:
        errors.append(abs(sc_t - sc_m) / max(sc_t, 1))
    elif sc_m > 0:
        errors.append(1.0)
    if target_feats["mean_isi"] > 0 and model_feats["mean_isi"] > 0:
        isi_err = abs(target_feats["mean_isi"] - model_feats["mean_isi"])
        errors.append(isi_err / max(target_feats["mean_isi"], 1e-6))
    v_range = max(target_feats["v_max"] - target_feats["v_min"], 1e-6)
    errors.append(abs(target_feats["v_rest"] - model_feats["v_rest"]) / v_range)
    return float(np.mean(errors))


def _evaluate_model(
    model_class: type[Any],
    model_name: str,
    params: dict[str, Any],
    voltage_target: np.ndarray[Any, Any],
    current: np.ndarray[Any, Any],
    dt: float,
    threshold: float,
    target_features: dict[str, Any],
    scale: float,
) -> FittedModel:
    simulated = _simulate(model_class, params, current, dt)
    features = extract_features(simulated, dt, threshold)
    rmse = _cost_rmse(voltage_target, simulated)
    feature_error = _cost_features(target_features, features)
    score = 0.5 * rmse / scale + 0.5 * feature_error
    if not np.isfinite(score):
        raise ValueError("fit score must be finite")
    return FittedModel(
        model_name,
        model_class,
        dict(params),
        rmse,
        feature_error,
        float(score),
        simulated,
        target_features,
        features,
    )


def _fit_single_model(
    model_class: type[Any],
    model_name: str,
    voltage_target: np.ndarray[Any, Any],
    current: np.ndarray[Any, Any],
    dt: float,
    threshold: float,
) -> FittedModel:
    """Keep the best valid bounded Powell and least-squares candidate."""
    signature = inspect.signature(model_class)
    fixed: dict[str, Any] = {}
    if "dt" in signature.parameters:
        fixed["dt"] = dt
    if "seed" in signature.parameters:
        fixed["seed"] = 0
    target_features = extract_features(voltage_target, dt, threshold)
    scale = max(float(np.std(voltage_target)), 1e-6)
    best = _evaluate_model(
        model_class,
        model_name,
        fixed,
        voltage_target,
        current,
        dt,
        threshold,
        target_features,
        scale,
    )
    defaults = {
        name: float(parameter.default)
        for name, parameter in signature.parameters.items()
        if name not in _STATE_PARAMETERS
        and isinstance(parameter.default, (float, np.floating))
        and np.isfinite(parameter.default)
    }
    if not defaults or best.combined_score == 0:
        return best
    names = list(defaults)
    lower = np.array(
        [min(value * 0.25, value * 4) if value != 0 else -1.0 for value in defaults.values()]
    )
    upper = np.array(
        [max(value * 0.25, value * 4) if value != 0 else 1.0 for value in defaults.values()]
    )
    centre = (lower + upper) / 2
    radius = (upper - lower) / 2
    initial = (np.array(list(defaults.values())) - centre) / radius

    def objective(coordinates: np.ndarray[Any, Any]) -> float:
        nonlocal best
        params = {**fixed, **dict(zip(names, (float(x) for x in centre + radius * coordinates)))}
        try:
            candidate = _evaluate_model(
                model_class,
                model_name,
                params,
                voltage_target,
                current,
                dt,
                threshold,
                target_features,
                scale,
            )
        except (ValueError, TypeError, RuntimeError, ArithmeticError):
            return 1e100
        if candidate.combined_score < best.combined_score:
            best = candidate
        return candidate.combined_score

    minimize(
        objective,
        initial,
        method="Powell",
        bounds=[(-1.0, 1.0)] * len(names),
        options={"maxfev": 512, "maxiter": 8, "xtol": 1e-4, "ftol": 1e-6},
    )

    def residual(coordinates: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        params = {**fixed, **dict(zip(names, (float(x) for x in centre + radius * coordinates)))}
        try:
            candidate = _evaluate_model(
                model_class,
                model_name,
                params,
                voltage_target,
                current,
                dt,
                threshold,
                target_features,
                scale,
            )
        except (ValueError, TypeError, RuntimeError, ArithmeticError):
            return np.full_like(voltage_target, 1e6)
        nonlocal best
        if candidate.combined_score < best.combined_score:
            best = candidate
        return np.asarray((candidate.simulated_voltage - voltage_target) / scale, dtype=np.float64)

    start = (np.array([best.params.get(name, defaults[name]) for name in names]) - centre) / radius
    least_squares(
        residual,
        np.clip(start, -1.0, 1.0),
        bounds=(-1.0, 1.0),
        max_nfev=64,
        ftol=1e-8,
        xtol=1e-8,
        gtol=1e-8,
    )
    return best


def fit(
    voltage: np.ndarray[Any, Any],
    current: np.ndarray[Any, Any],
    dt: float = 0.1,
    threshold: float = 0.0,
    candidates: list[str] | None = None,
    top_k: int = 5,
) -> list[FittedModel]:
    """Fit and rank valid neuron responses using bounded deterministic search.

    Parameters
    ----------
    voltage : np.ndarray[Any, Any]
        Nonempty finite real one-dimensional target voltage trace.
    current : np.ndarray[Any, Any]
        Finite real current trace with exactly the same shape.
    dt : float, default=0.1
        Positive finite timestep in milliseconds, retained in replay parameters.
    threshold : float, default=0.0
        Finite spike-detection threshold.
    candidates : list[str] | None, default=None
        Names of neuron models. Default: ten models with a membrane voltage. A name that no model
        has, a model without a voltage ``v`` and one that cannot follow the current are left out.
    top_k : int, default=5
        Positive non-boolean number of best results to return.

    Returns
    -------
    list[FittedModel]
        Results ranked by combined voltage/feature score. Parameters include
        fixed timestep and seed where supported. Search retains the valid
        baseline and never returns a worse score merely because a trial failed.

    Raises
    ------
    ValueError
        If recordings, timestep, threshold or discrete controls are invalid.

    Notes
    -----
    Every candidate that is left out gives a ``RuntimeWarning`` with the reason.
    """
    voltage = _real_trace(voltage, "voltage")
    current = _real_trace(current, "current")
    if voltage.shape != current.shape:
        raise ValueError("voltage and current must have the same shape")
    _require_time_step(dt)
    if isinstance(threshold, bool) or not isinstance(threshold, Real) or not np.isfinite(threshold):
        raise ValueError("threshold must be finite and real")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")
    if candidates is None:
        candidates = _FITTABLE_MODELS
    if not isinstance(candidates, list) or any(not isinstance(name, str) for name in candidates):
        raise ValueError("candidates must be a list of model names")
    results = []
    for name in candidates:
        try:
            result = _fit_single_model(
                _get_model_class(name), name, voltage, current, dt, threshold
            )
        except (ValueError, TypeError, RuntimeError, ArithmeticError) as exc:
            reason = f"{name} is left out of the fit: {exc}"
            warnings.warn(reason, RuntimeWarning, stacklevel=2)
            continue
        results.append(result)
    results.sort(key=lambda result: result.combined_score)
    return results[:top_k]
