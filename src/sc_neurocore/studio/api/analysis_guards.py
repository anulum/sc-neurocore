# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio synchronous analysis guards

"""Project and enforce synchronous Studio analysis costs."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from functools import partial
from typing import Any

from fastapi import HTTPException

from sc_neurocore.studio.analysis import (
    HeatmapProgress,
    bifurcation_sweep,
    fi_curve_sweep,
    heatmap_2d,
    sensitivity_analysis,
)
from sc_neurocore.studio.analysis_manifest import (
    attach_analysis_result_manifest,
    infer_analysis_source,
)
from sc_neurocore.studio.api.schemas import (
    BifurcationRequest,
    FICurveRequest,
    FreqResponseRequest,
    ModelSimulateRequest,
    SensitivityRequest,
    SimulateRequest,
)
from sc_neurocore.studio.experiment_spec import (
    ExperimentRejected,
    ExperimentSpec,
    resolve_model_experiment,
    resolve_ode_experiment,
)
from sc_neurocore.studio.frequency_response import frequency_response
from sc_neurocore.studio.models import list_models, simulate_model
from sc_neurocore.studio.platform import (
    AnalysisBudget,
    AnalysisBudgetError,
    AnalysisCost,
    StudioRuntimeSettings,
    enforce_analysis_budget,
    evaluate_analysis_cost,
    evaluate_multi_config_cost,
    evaluate_nullcline_grid_cost,
    ModelCostFactors,
    resolve_model_cost_factors,
    resolve_request_timestep,
)
from sc_neurocore.studio.simulation import MAX_STEPS, simulate


def _analysis_budget_from_settings(settings: StudioRuntimeSettings) -> AnalysisBudget:
    """Build the synchronous analysis execution budget from runtime settings."""
    return AnalysisBudget(
        max_steps_per_simulation=settings.max_sync_analysis_steps_per_simulation,
        max_total_steps=settings.max_sync_analysis_total_steps,
        max_simulations=settings.max_sync_analysis_simulations,
    )


def _guard_analysis_request(
    budget: AnalysisBudget,
    *,
    simulation_count: int,
    duration: float,
    dt: float | None,
    model_name: str | None = None,
    params: Mapping[str, object] | None = None,
) -> None:
    """Reject an analysis request whose projected synchronous cost is over budget.

    Parameters
    ----------
    budget:
        Active synchronous analysis ceilings.
    simulation_count:
        Number of simulations the request drives.
    duration:
        Shared simulated time span in milliseconds.
    dt:
        Shared timestep in milliseconds, or ``None`` when the request defers to
        the model default.
    model_name:
        Catalogue model the request drives, when it names one. Its resolved
        timestep, integrator substeps and declared state count weight the
        projection, so a substepped ten-variable model is not budgeted as a
        scalar Euler map. A request with no model keeps the scalar weight.

    params:
        Model overrides that can set the effective integration clock.

    Raises
    ------
    HTTPException
        With status 422 and a path-free budget detail when the request exceeds
        the configured synchronous analysis budget.
    """
    factors = (
        resolve_model_cost_factors(model_name, dt, params=params)
        if model_name
        else ModelCostFactors(dt=resolve_request_timestep(dt), substeps=1, state_count=1)
    )
    _guard_weighted_analysis(budget, simulation_count, duration, factors)


def _guard_weighted_analysis(
    budget: AnalysisBudget, simulation_count: int, duration: float, factors: ModelCostFactors
) -> None:
    """Enforce the configured limits against an already resolved work projection."""
    try:
        cost = evaluate_analysis_cost(
            simulation_count=simulation_count,
            duration=duration,
            dt=factors.dt,
            work_per_step=factors.work_per_step,
        )
        enforce_analysis_budget(cost, budget)
    except AnalysisBudgetError as exc:
        retryable = exc.limit != "timestep"
        detail: dict[str, object] = dict(exc.to_public_detail())
        detail.update(
            {
                "async_required": retryable,
                "evidence_classification": "analysis",
                "execution_mode": "job_required" if retryable else "refused",
                "recommended_route": "POST /api/analysis/jobs" if retryable else None,
                "schema_version": "studio.analysis.budget.v1",
            }
        )
        raise HTTPException(status_code=422, detail=detail) from None


def heatmap_cost_factors(request: Mapping[str, Any]) -> ModelCostFactors:
    """Resolve the shortest catalogue timestep as a bound for all grid cells.

    Each axis replaces an identically named constructor override. A timestep
    on either axis takes its least endpoint, regardless of traversal order.
    Equation grids use their single configured timestep.
    """
    dt = request.get("dt")
    if not (model_name := request.get("model_name")):
        return ModelCostFactors(dt=resolve_request_timestep(dt), substeps=1, state_count=1)
    params = {
        **(request.get("params") or {}),
        request["param_x"]: min(request["x_min"], request["x_max"]),
        request["param_y"]: min(request["y_min"], request["y_max"]),
    }
    return resolve_model_cost_factors(model_name, dt, params=params)


def guard_heatmap_budget(budget: AnalysisBudget, request: Mapping[str, Any]) -> None:
    """Bound each synchronous heatmap cell by the highest projected cost."""
    _guard_weighted_analysis(
        budget,
        request["x_steps"] * request["y_steps"],
        request["duration"],
        heatmap_cost_factors(request),
    )


def _guard_multi_config_analysis_request(
    budget: AnalysisBudget,
    configs: Sequence[ModelSimulateRequest | SimulateRequest],
) -> None:
    """Reject a multi-config analysis request whose projected cost is over budget.

    Parameters
    ----------
    budget:
        Active synchronous analysis ceilings.
    configs:
        Validated simulations, using each catalogue model's own clock and
        computational weight.

    Raises
    ------
    HTTPException
        With status 422 and a path-free budget detail when the request exceeds
        the configured synchronous analysis budget.
    """
    projected: list[tuple[float, float] | tuple[float, float, int]] = []
    for request in configs:
        if isinstance(request, ModelSimulateRequest):
            factors = resolve_model_cost_factors(request.name, request.dt, params=request.params)
            projected.append((request.duration, factors.dt, factors.work_per_step))
        else:
            projected.append((request.duration, request.dt))
    try:
        cost = evaluate_multi_config_cost(projected)
        enforce_analysis_budget(cost, budget)
    except AnalysisBudgetError as exc:
        raise HTTPException(status_code=422, detail=exc.to_public_detail()) from None


def _guard_nullcline_grid_request(
    budget: AnalysisBudget,
    *,
    grid_size: int,
    equation_count: int,
) -> None:
    """Reject a nullcline grid that exceeds the synchronous analysis budget.

    Parameters
    ----------
    budget:
        Active synchronous analysis ceilings.
    grid_size:
        Number of points per axis in the requested nullcline grid.
    equation_count:
        Number of ODE right-hand-side expressions evaluated at each grid point.

    Raises
    ------
    HTTPException
        With status 422 and a path-free budget detail when the grid exceeds the
        configured synchronous analysis budget.
    """
    try:
        cost = evaluate_nullcline_grid_cost(
            grid_size=grid_size,
            equation_count=equation_count,
        )
        enforce_analysis_budget(cost, budget)
    except AnalysisBudgetError as exc:
        raise HTTPException(status_code=422, detail=exc.to_public_detail()) from None


def _guard_model_scan_request(
    budget: AnalysisBudget,
    *,
    model_count: int,
    duration: float,
    models: Sequence[Mapping[str, Any]] | None = None,
) -> None:
    """Reject a catalogue model scan whose projected synchronous cost is over budget.

    Parameters
    ----------
    budget:
        Active synchronous analysis ceilings.
    model_count:
        Runtime catalogue size. Check fan-out before resolving details. Each
        model is then charged for its own clock and state work up to the
        runner's step cap.
    duration:
        Shared model-scan duration in milliseconds.
    models:
        Already acquired catalogue entries when the scan worker supplies them.

    Raises
    ------
    HTTPException
        With status 422 and a path-free budget detail when the scan exceeds the
        configured synchronous analysis budget. The detail marks the scan as
        ``job_required`` so clients must use the async model-scan job route
        rather than blocking the HTTP worker on a full-catalogue simulation.
    """
    try:
        enforce_analysis_budget(AnalysisCost(model_count, 0, 0), budget)
        catalogue = list_models() if models is None else models
        factors = (resolve_model_cost_factors(entry["name"], None) for entry in catalogue)
        configs = [(duration, model.dt, model.work_per_step) for model in factors]
        cost = evaluate_multi_config_cost(configs, step_cap=MAX_STEPS)
        enforce_analysis_budget(cost, budget)
    except AnalysisBudgetError as exc:
        detail = dict(exc.to_public_detail())
        detail.update(
            {
                "async_required": True,
                "evidence_classification": "analysis",
                "execution_mode": "job_required",
                "recommended_route": "POST /api/models/scan/jobs",
                "schema_version": "studio.model-scan.v1",
            }
        )
        raise HTTPException(status_code=422, detail=detail) from None


def _guard_simulation_request(
    budget: AnalysisBudget, request: ModelSimulateRequest | SimulateRequest
) -> None:
    """Apply the same single-run budget to simulations and replay exports."""
    model = request if isinstance(request, ModelSimulateRequest) else None
    _guard_analysis_request(
        budget,
        simulation_count=1,
        duration=request.duration,
        dt=request.dt,
        model_name=model.name if model is not None else None,
        params=model.params if model is not None else None,
    )


def _attach_analysis_metadata(
    analysis_type: str,
    request_payload: dict[str, Any],
    result_payload: dict[str, Any],
) -> dict[str, Any]:
    """Attach path-free analysis metadata to one Studio analysis response."""
    return attach_analysis_result_manifest(
        analysis_type=analysis_type,
        source=infer_analysis_source(request_payload),
        request_payload=request_payload,
        result_payload=result_payload,
    )


def run_fi_curve_analysis(request: FICurveRequest, *, max_steps: int = MAX_STEPS) -> dict[str, Any]:
    """Resolve one trial for the sweep and reset to it at each current.

    Parameters
    ----------
    request : FICurveRequest
        The validated request.
    max_steps : int, default=MAX_STEPS
        Steps that one run may take: the synchronous limit, or the limit of a job.

    Returns
    -------
    dict[str, Any]
        The measured analysis with its trial and its metadata.
    """
    config = request.model_dump()
    start = {**config, "current": request.i_min}
    if request.model_name:
        spec = resolve_model_experiment({**start, "name": request.model_name}, max_steps=max_steps)
        simulate_point = partial(simulate_model, **spec.run_kwargs)
    else:
        spec = resolve_ode_experiment(start, max_steps=max_steps)
        simulate_point = partial(simulate, **spec.run_kwargs)
    result = fi_curve_sweep(simulate_point, request.i_min, request.i_max, request.i_steps)
    result["randomness"] = spec.to_public_dict()["randomness"]
    return _attach_analysis_metadata("fi_curve", config, result)


def run_sensitivity_analysis(
    request: SensitivityRequest, *, max_steps: int = MAX_STEPS
) -> dict[str, Any]:
    """Hold the resolved seed and drive fixed while estimating parameter elasticity.

    Parameters
    ----------
    request : SensitivityRequest
        The validated request.
    max_steps : int, default=MAX_STEPS
        Steps that one run may take: the synchronous limit, or the limit of a job.

    Returns
    -------
    dict[str, Any]
        The measured analysis with its trial and its metadata.
    """
    config = request.model_dump()
    spec = (
        resolve_model_experiment({**config, "name": request.model_name}, max_steps=max_steps)
        if request.model_name
        else resolve_ode_experiment(config, max_steps=max_steps)
    )

    def simulate_point(*, params: dict[str, float | int]) -> dict[str, Any]:
        if spec.source == "model":
            baseline = spec.run_kwargs["param_overrides"] or {}
            return simulate_model(**{**spec.run_kwargs, "param_overrides": {**baseline, **params}})
        return simulate(**{**spec.run_kwargs, "params": params})

    params = request.perturbation_parameters()
    result = sensitivity_analysis(simulate_point, {"params": params}, list(params))
    result["randomness"] = spec.to_public_dict()["randomness"]
    return _attach_analysis_metadata("sensitivity", config, result)


def run_frequency_response_analysis(request: FreqResponseRequest) -> dict[str, Any]:
    """Measure each admitted frequency from the same resolved trial and clock."""
    config = request.model_dump()
    start = {**config, "current": request.bias}
    if request.model_name:
        spec = resolve_model_experiment({**start, "name": request.model_name})
        simulate_point = partial(simulate_model, **spec.run_kwargs)
    else:
        spec = resolve_ode_experiment(start)
        simulate_point = partial(simulate, **spec.run_kwargs)
    result = frequency_response(
        simulate_point,
        {},
        request.freq_min,
        request.freq_max,
        request.n_freqs,
        bias=request.bias,
        depth=request.depth,
        effective_step_ms=spec.dt,
    )
    result["randomness"] = spec.to_public_dict()["randomness"]
    return _attach_analysis_metadata("frequency_response", config, result)


def validate_parameter_sweep_trial(request: Mapping[str, Any], *axes: str) -> bool:
    """Return whether a seed is swept and refuse any competing trial inputs."""
    seed_axis = bool(request.get("model_name")) and "seed" in axes
    if seed_axis and (
        request.get("seed") is not None
        or "seed" in (request.get("params") or {})
        or request.get("trial") == "fresh"
    ):
        raise ExperimentRejected(
            field="seed",
            reason="a seed axis cannot be combined with another seed or a fresh trial",
        )
    return seed_axis


def _run_parameter_sweep(
    request: dict[str, Any],
    sweep: Callable[[Callable[..., dict[str, Any]]], dict[str, Any]],
    *,
    seed_axis: bool,
    max_steps: int,
) -> dict[str, Any]:
    """Measure a sweep with one resolved trial or an explicit seed coordinate."""
    model_name = request.get("model_name")
    spec: ExperimentSpec | None = None
    randomness: dict[str, Any] = {}
    if seed_axis:
        randomness = {
            "kind": "seeded-model",
            "seed": None,
            "seed_source": "sweep-axis",
            "trial": "replay",
            "effective_trial": "replay",
            "generator": "model seed field",
        }

    def simulate_point(**point: Any) -> dict[str, Any]:
        nonlocal spec, randomness
        if spec is None:
            if model_name:
                spec = resolve_model_experiment({**point, "name": model_name}, max_steps=max_steps)
            else:
                spec = resolve_ode_experiment(
                    {**point, "dt": resolve_request_timestep(point.get("dt"))},
                    max_steps=max_steps,
                )
            if not seed_axis:
                randomness = spec.to_public_dict()["randomness"]
        params = point["params"]
        if model_name:
            if randomness["seed"] is not None:
                params = {**params, "seed": randomness["seed"]}
            run = simulate_model(**{**spec.run_kwargs, "param_overrides": params})
            if run["effective_inputs"]["step_ms"] < spec.dt:
                # A shorter swept time step needs more steps than the first point did.
                resolve_model_experiment({**point, "name": model_name}, max_steps=max_steps)
            return run
        return simulate(**{**spec.run_kwargs, "params": params})

    result = sweep(simulate_point)
    result["randomness"] = randomness
    return result


def run_bifurcation_analysis(
    request: BifurcationRequest, *, max_steps: int = MAX_STEPS
) -> dict[str, Any]:
    """Measure seeded late-trace extrema for each point of the requested axis.

    Parameters
    ----------
    request : BifurcationRequest
        The validated request.
    max_steps : int, default=MAX_STEPS
        Steps that one run may take: the synchronous limit, or the limit of a job.

    Returns
    -------
    dict[str, Any]
        The measured analysis with its trial and its metadata.

    Raises
    ------
    ExperimentRejected
        A swept seed is no exact integer of the plot, or competes with another one.
    """
    config = request.model_dump()
    seed_axis = validate_parameter_sweep_trial(config, request.sweep_param)
    if seed_axis and max(abs(request.sweep_min), abs(request.sweep_max)) >= 2**53:
        raise ExperimentRejected(
            field="seed", reason="a seed axis must stay within the exact integer range of the plot"
        )
    sweep = partial(
        bifurcation_sweep,
        base_config=config,
        param_name=request.sweep_param,
        param_min=request.sweep_min,
        param_max=request.sweep_max,
        n_values=request.sweep_steps,
        variable=request.variable,
    )
    result = _run_parameter_sweep(config, sweep, seed_axis=seed_axis, max_steps=max_steps)
    return _attach_analysis_metadata("bifurcation", config, result)


def run_heatmap_analysis(
    request: dict[str, Any],
    progress: HeatmapProgress | None = None,
    *,
    max_steps: int = MAX_STEPS,
) -> dict[str, Any]:
    """Measure a grid with one resolved trial, or a seed specified by an axis.

    Parameters
    ----------
    request : dict[str, Any]
        The validated request.
    progress : HeatmapProgress | None, default=None
        Told the number of finished points before each run.
    max_steps : int, default=MAX_STEPS
        Steps that one run may take: the synchronous limit, or the limit of a job.

    Returns
    -------
    dict[str, Any]
        The measured analysis with its trial and its metadata.
    """
    seed_axis = validate_parameter_sweep_trial(request, request["param_x"], request["param_y"])
    sweep = partial(
        heatmap_2d,
        base_config=request,
        param_x=request["param_x"],
        x_min=request["x_min"],
        x_max=request["x_max"],
        x_steps=request["x_steps"],
        param_y=request["param_y"],
        y_min=request["y_min"],
        y_max=request["y_max"],
        y_steps=request["y_steps"],
        progress=progress,
    )
    result = _run_parameter_sweep(request, sweep, seed_axis=seed_axis, max_steps=max_steps)
    return _attach_analysis_metadata("heatmap", request, result)
