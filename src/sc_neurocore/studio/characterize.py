# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — One-click model characterisation for Studio

"""Measure one baseline, a sampled firing-rate curve and local perturbations."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from sys import float_info
from typing import Any, Literal

import numpy as np

from sc_neurocore.studio.analysis_contract import (
    MODEL_DEFINED_UNIT,
    DomainStatus,
    MetricContract,
    attach_contract,
)
from sc_neurocore.studio.analysis_manifest import attach_analysis_result_manifest
from sc_neurocore.studio.experiment_spec import (
    ExperimentRejected,
    resolve_model_experiment,
    run_experiment,
    run_model_analysis_sample,
)
from sc_neurocore.studio.firing_pattern import classify_firing_pattern
from sc_neurocore.studio.model_run_contract import (
    ModelInputError,
    ModelSimulationFailure,
    resolve_model_run_inputs,
)
from sc_neurocore.studio.replay_pack import pinned_request
from sc_neurocore.studio.trace_projection import full_state_traces

CHARACTERIZE_SAMPLES = 20
CHARACTERIZE_MAX_PARAMS = 15
CharacterizeProgress = Callable[[str, int, str], None]
PointStatus = Literal["measured", "refused", "failed"]
Simulate = Callable[..., dict[str, Any]]


def _catalogue_simulation_count(params: Mapping[str, Any] | None) -> int:
    """Budget the baseline, current sweep and two probes per varied parameter.

    A legacy constructor seed becomes the fixed trial in pinned_request.
    Exclude it before applying the cap, just as the measurement does.
    """
    varied = len((params or {}).keys() - {"seed"})
    return 1 + CHARACTERIZE_SAMPLES + 2 * min(CHARACTERIZE_MAX_PARAMS, varied)


@dataclass(frozen=True, slots=True)
class RateObservation:
    """A measured rate or the authored domain or numerical refusal."""

    rate: float | None
    status: PointStatus
    reason: str | None = None

    def at(self, value: float | int) -> dict[str, Any]:
        """Attach the actual input value to a perturbation observation."""
        return {"value": value, "rate_hz": self.rate, "status": self.status, "reason": self.reason}


def _rate(result: dict[str, Any]) -> float:
    """Read a finite nonnegative rate, letting malformed simulator results fail."""
    value = float(result["stats"]["rate_hz"])
    if not math.isfinite(value) or value < 0.0:
        raise RuntimeError("Simulator returned an invalid firing rate")
    return value


def _observe(simulate: Simulate, config: dict[str, Any]) -> RateObservation:
    """Run one point and retain only authored domain or numerical failures."""
    try:
        return RateObservation(_rate(simulate(**config)), "measured")
    except (ModelInputError, ExperimentRejected) as refusal:
        return RateObservation(None, "refused", str(refusal))
    except ModelSimulationFailure as failure:
        return RateObservation(None, "failed", failure.diagnostic)


def _threshold(
    currents: list[float], samples: list[RateObservation], base_current: float, base_rate: float
) -> dict[str, Any]:
    """Bound the first observed firing point with measured silence and baseline evidence."""
    observed = [(current, point.rate) for current, point in zip(currents, samples, strict=True)]
    stepped_upper = min(
        (current for current, rate in observed if rate is not None and rate > 0), default=None
    )
    observed.append((base_current, base_rate))
    upper = min(
        (current for current, rate in observed if rate is not None and rate > 0), default=None
    )
    step = currents[1] - currents[0]
    if upper is None:
        silent = all(point.status == "measured" for point in samples)
        return {
            "status": "no_firing_observed" if silent else "unknown",
            "lower": None,
            "upper": None,
            "grid_step": step,
        }
    lower = max(
        (current for current, rate in observed if rate == 0.0 and current < upper), default=None
    )
    gap = any(
        rate is None and (lower is None or lower < current) and current < upper
        for current, rate in observed
    )
    return {
        "status": "partial" if lower is None or gap or upper != stepped_upper else "bracketed",
        "lower": lower,
        "upper": upper,
        "grid_step": step,
    }


def _observe_perturbation(
    simulate: Simulate,
    config: dict[str, Any],
    params: dict[str, float | int],
    name: str,
    value: float | int,
) -> RateObservation | None:
    """Run a representable perturbation and preserve exact integer inputs."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return _observe(simulate, {**config, "params": {**params, name: value}})


def _sensitivity(
    simulate: Simulate,
    base_config: dict[str, Any],
    params: dict[str, float | int],
    integer_params: frozenset[str],
    progress: CharacterizeProgress,
) -> list[dict[str, Any]]:
    """Perturb the first requested constructor values and retain both attempted sides."""
    rows: list[dict[str, Any]] = []
    selected = list(params.items())[:CHARACTERIZE_MAX_PARAMS]
    total = 1 + CHARACTERIZE_SAMPLES + 2 * len(selected)
    for index, (name, value) in enumerate(selected):
        percent = (1 + CHARACTERIZE_SAMPLES + 2 * index) * 100 // total
        progress("sensitivity", percent, f"Sensitivity {index + 1}/{len(selected)}: {name}")
        delta = 1 if name in integer_params else abs(value) * 0.1
        if delta == 0:
            rows.append(
                {
                    "param": name,
                    "status": "not_perturbable",
                    "rate_change": None,
                    "reason": "A relative perturbation has no scale at zero.",
                }
            )
            continue
        low, high = value - delta, value + delta
        left = _observe_perturbation(simulate, base_config, params, name, low)
        progress(
            "sensitivity",
            percent + 100 // total,
            f"Sensitivity {index + 1}/{len(selected)}: {name}",
        )
        right = _observe_perturbation(simulate, base_config, params, name, high)
        if left is None or right is None:
            row: dict[str, Any] = {
                "param": name,
                "status": "refused",
                "rate_change": None,
                "reason": "A relative perturbation is outside the finite floating-point range.",
            }
            if left is not None:
                row["lower"] = left.at(low)
            if right is not None:
                row["upper"] = right.at(high)
            rows.append(row)
            continue
        change = (
            abs(right.rate - left.rate)
            if left.rate is not None and right.rate is not None
            else None
        )
        rows.append(
            {
                "param": name,
                "status": "measured"
                if change is not None
                else "failed"
                if "failed" in (left.status, right.status)
                else "refused",
                "rate_change": change,
                "lower": left.at(low),
                "upper": right.at(high),
            }
        )
    return rows


def _state_ranges(trace: dict[str, Any]) -> dict[str, dict[str, float]]:
    """Summarise the baseline without overflowing the sum of finite samples."""
    ranges = {}
    for name, values in full_state_traces(trace).items():
        samples = np.asarray(values, dtype=np.float64)
        minimum = float(np.min(samples))
        maximum = float(np.max(samples))
        magnitude = max(abs(minimum), abs(maximum))
        if magnitude >= float_info.max / samples.size:
            mean = float(np.mean(samples / magnitude)) * magnitude
        else:
            mean = float(np.mean(samples))
        ranges[name] = {
            "min": round(minimum, 2),
            "max": round(maximum, 2),
            "mean": round(mean, 2),
        }
    return ranges


def _no_progress(step: str, percent: int, message: str) -> None:
    """Run synchronously without emitting progress frames."""


def characterize_model(
    simulate: Simulate,
    base_config: dict[str, Any],
    *,
    integer_params: frozenset[str] = frozenset(),
    progress: CharacterizeProgress = _no_progress,
    simulate_baseline: Simulate | None = None,
) -> dict[str, Any]:
    """Characterise a simulation on one baseline protocol and sampled domain.

    Use nullable rates for uncomputed points and a measured onset interval
    instead of an exact rheobase. The parameters of the request are varied in
    their order up to ``CHARACTERIZE_MAX_PARAMS``; ``sensitivity_untried`` names
    those behind it. A callback may observe work or cancel it between individual
    simulations. Unexpected simulator failures propagate.
    """
    base_current = float(base_config.get("current", 10.0))
    step_limit = max(abs(base_current) * 3.0, 50.0)
    if not math.isfinite(step_limit):
        raise ModelInputError(
            model=base_config.get("name"),
            field="current",
            reason="current is too large for a finite sweep",
        )
    progress("trace", 0, "Running baseline simulation")
    baseline = simulate if simulate_baseline is None else simulate_baseline
    trace = baseline(**base_config)
    base_rate = _rate(trace)
    pattern = classify_firing_pattern(trace["spikes"], trace["n_steps"], trace["dt"])
    currents: list[float] = np.linspace(0.0, step_limit, CHARACTERIZE_SAMPLES).tolist()
    samples = []
    params = base_config.get("params") or {}
    total = 1 + CHARACTERIZE_SAMPLES + 2 * min(CHARACTERIZE_MAX_PARAMS, len(params))
    for index, current in enumerate(currents):
        progress(
            "fi_curve", (1 + index) * 100 // total, f"f-I curve {index + 1}/{CHARACTERIZE_SAMPLES}"
        )
        samples.append(_observe(simulate, {**base_config, "current": current}))
    threshold = _threshold(currents, samples, base_current, base_rate)
    ranks = _sensitivity(simulate, base_config, params, integer_params, progress)
    untried = list(params)[CHARACTERIZE_MAX_PARAMS:]
    measured = [point.rate for point in samples if point.rate is not None]
    protocol = trace.get("experiment", {}).get("protocol", {})
    drive_unit = protocol.get("drive_unit") or MODEL_DEFINED_UNIT
    domain: DomainStatus = (
        "empty"
        if not measured
        else "complete"
        if len(measured) == len(samples)
        and not untried
        and all(row["status"] == "measured" for row in ranks)
        else "partial"
    )
    top = sorted(
        (
            {"param": row["param"], "rate_change": row["rate_change"]}
            for row in ranks
            if row["rate_change"] is not None
        ),
        key=lambda row: row["rate_change"],
        reverse=True,
    )
    payload: dict[str, Any] = {
        "pattern": pattern,
        "base_run": {"current": base_current, "rate_hz": base_rate, "protocol": protocol},
        "fi_curve": {
            "currents": currents,
            "rates": [point.rate for point in samples],
            "statuses": [point.status for point in samples],
            "reasons": [point.reason for point in samples],
        },
        "threshold": threshold,
        "threshold_current": threshold["upper"] if threshold["status"] == "bracketed" else None,
        "max_rate": max(measured, default=None),
        "state_ranges": _state_ranges(trace),
        "top_sensitivities": top[:5],
        "sensitivity": ranks,
        "sensitivity_untried": untried,
        "spike_count": trace["spike_count"],
        "stats": trace["stats"],
    }
    return attach_contract(
        payload,
        MetricContract(
            kind="characterize",
            definition="rates measured on the requested drive; sampled onset bounded by observed silence and firing; sensitivity is the absolute change of rate between two parameter values",
            units={"current": drive_unit, "rates": "Hz", "rate_change": "Hz"},
            applicability=(
                "All observations use the requested drive protocol and simulation duration.",
            ),
            limitations=(
                "An onset interval describes the sampled observations at the stated grid resolution, not a resolved rheobase.",
                "Refused or failed samples have no measured rate.",
                f"Only the first {CHARACTERIZE_MAX_PARAMS} parameters of the request are varied; sensitivity_untried names the others.",
            ),
            domain=domain,
            domain_detail={
                "samples": len(samples),
                "measured": len(measured),
                "sensitivity_attempted": len(ranks),
                "sensitivity_measured": len(top),
                "sensitivity_untried": len(untried),
            },
        ),
    )


def characterize_catalogue(
    request: dict[str, Any], *, progress: CharacterizeProgress = _no_progress
) -> dict[str, Any]:
    """Measure one recorded trial across the baseline, sweep and perturbations."""
    spec = resolve_model_experiment(request, has_job=False)
    replay = pinned_request(request, spec)
    inputs = resolve_model_run_inputs(request["name"], replay.get("params"), request.get("dt"))
    integer_params = frozenset(
        name for name, parameter in inputs.contracts.overridable.items() if parameter.kind == "int"
    )

    def baseline(**_config: Any) -> dict[str, Any]:
        """Run the original resolution so a drawn seed retains its provenance."""
        return run_experiment(spec)

    def sample(**config: Any) -> dict[str, Any]:
        """Run each new drive or parameter combination with the recorded seed."""
        return run_model_analysis_sample(config)

    result = characterize_model(
        sample,
        replay,
        integer_params=integer_params,
        progress=progress,
        simulate_baseline=baseline,
    )
    result["randomness"] = spec.to_public_dict()["randomness"]
    return attach_analysis_result_manifest(
        analysis_type="characterize", source="model", request_payload=request, result_payload=result
    )
