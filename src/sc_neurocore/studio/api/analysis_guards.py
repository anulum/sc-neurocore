# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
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
    heatmap_diagonal,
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
    HeatmapRequest,
    ModelSimulateRequest,
    SensitivityRequest,
    SimulateRequest,
)
from sc_neurocore.studio.experiment_spec import (
    MODEL_REQUEST_FIELDS,
    ODE_REQUEST_FIELDS,
    ExperimentRejected,
    ExperimentSpec,
    first_step_arguments,
    resolve_model_experiment,
    resolve_ode_experiment,
    validate_analysis_trial,
)
from sc_neurocore.studio.frequency_response import frequency_response
from sc_neurocore.studio.model_catalogue import MAX_PLOT_SEED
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

SweepRequest = (
    BifurcationRequest | FICurveRequest | FreqResponseRequest | HeatmapRequest | SensitivityRequest
)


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
    has_job: bool = True,
) -> None:
    """Reject an analysis request whose projected synchronous cost is over budget.

    Parameters
    ----------
    budget : AnalysisBudget
        Active synchronous analysis ceilings.
    simulation_count : int
        Number of simulations the request drives.
    duration : float
        Shared simulated time span in milliseconds.
    dt : float | None
        Shared timestep in milliseconds, or ``None`` when the request defers to
        the model default.
    model_name : str | None, default=None
        Catalogue model the request drives, when it names one. Its resolved
        timestep, integrator substeps and declared state count weight the
        projection, so a substepped ten-variable model is not budgeted as a
        scalar Euler map. A request with no model keeps the scalar weight.
    params : Mapping[str, object] | None, default=None
        Model overrides that can set the effective integration clock.
    has_job : bool, default=True
        Whether a job can answer the request, so that the refusal names its route.

    Notes
    -----
    A called function raises ``HTTPException``: with status 422 and a path-free budget detail when
    the request exceeds the configured synchronous analysis budget.
    """
    factors = (
        resolve_model_cost_factors(model_name, dt, params=params)
        if model_name
        else ModelCostFactors(dt=resolve_request_timestep(dt), substeps=1, state_count=1)
    )
    _guard_weighted_analysis(budget, simulation_count, duration, factors, has_job=has_job)


def _guard_weighted_analysis(
    budget: AnalysisBudget,
    simulation_count: int,
    duration: float,
    factors: ModelCostFactors,
    *,
    has_job: bool = True,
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
        retryable = has_job and exc.limit != "timestep"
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
    budget : AnalysisBudget
        Active synchronous analysis ceilings.
    configs : Sequence[ModelSimulateRequest | SimulateRequest]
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
    budget : AnalysisBudget
        Active synchronous analysis ceilings.
    grid_size : int
        Number of points per axis in the requested nullcline grid.
    equation_count : int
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
    budget : AnalysisBudget
        Active synchronous analysis ceilings.
    model_count : int
        Runtime catalogue size. Check fan-out before resolving details. Each
        model is then charged for its own clock and state work up to the
        runner's step cap.
    duration : float
        Shared model-scan duration in milliseconds.
    models : Sequence[Mapping[str, Any]] | None, default=None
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
    budget: AnalysisBudget,
    request: ModelSimulateRequest | SimulateRequest,
    *,
    has_job: bool = True,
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
        has_job=has_job,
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


def _run_arguments(spec: ExperimentSpec, first_step: bool) -> dict[str, Any]:
    """Return the arguments of a whole run of an experiment, or of its first step."""
    return first_step_arguments(spec) if first_step else spec.run_kwargs


def _resolve_run(
    request: Mapping[str, Any], model_name: str | None, *, max_steps: int
) -> ExperimentSpec:
    """Resolve the run that an analysis describes beside the fields of its sweep."""
    fields = MODEL_REQUEST_FIELDS if model_name else ODE_REQUEST_FIELDS
    run = {name: request[name] for name in fields if name in request}
    if model_name:
        return resolve_model_experiment({**run, "name": model_name}, max_steps=max_steps)
    return resolve_ode_experiment(run, max_steps=max_steps)


def _measure_fi_curve(
    request: FICurveRequest, config: dict[str, Any], *, max_steps: int, first_step: bool = False
) -> dict[str, Any]:
    """Run every current of the curve from one resolved trial."""
    start = {**config, "current": request.i_min}
    spec = _resolve_run(start, request.model_name, max_steps=max_steps)
    run = simulate_model if spec.source == "model" else simulate
    simulate_point = partial(run, **_run_arguments(spec, first_step))
    result = fi_curve_sweep(simulate_point, request.i_min, request.i_max, request.i_steps)
    result["randomness"] = spec.to_public_dict()["randomness"]
    return result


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
    result = _measure_fi_curve(request, config, max_steps=max_steps)
    return _attach_analysis_metadata("fi_curve", config, result)


def _measure_sensitivity(
    request: SensitivityRequest, config: dict[str, Any], *, max_steps: int, first_step: bool = False
) -> dict[str, Any]:
    """Run the base configuration and both perturbations of every parameter."""
    spec = _resolve_run(config, request.model_name, max_steps=max_steps)
    arguments = _run_arguments(spec, first_step)

    def simulate_point(*, params: dict[str, float | int]) -> dict[str, Any]:
        if spec.source == "model":
            baseline = arguments["param_overrides"] or {}
            return simulate_model(**{**arguments, "param_overrides": {**baseline, **params}})
        return simulate(**{**arguments, "params": params})

    params = request.perturbation_parameters()
    result = sensitivity_analysis(simulate_point, {"params": params}, list(params))
    result["randomness"] = spec.to_public_dict()["randomness"]
    return result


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
    result = _measure_sensitivity(request, config, max_steps=max_steps)
    return _attach_analysis_metadata("sensitivity", config, result)


def _measure_frequency_response(
    request: FreqResponseRequest,
    config: dict[str, Any],
    *,
    max_steps: int,
    first_step: bool = False,
) -> dict[str, Any]:
    """Run every frequency of the sweep from one resolved trial and clock."""
    start = {**config, "current": request.bias}
    spec = _resolve_run(start, request.model_name, max_steps=max_steps)
    run = simulate_model if spec.source == "model" else simulate
    simulate_point = partial(run, **_run_arguments(spec, first_step))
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
    return result


def run_frequency_response_analysis(
    request: FreqResponseRequest, *, max_steps: int = MAX_STEPS
) -> dict[str, Any]:
    """Measure each admitted frequency from the same resolved trial and clock.

    Parameters
    ----------
    request : FreqResponseRequest
        The validated request.
    max_steps : int, default=MAX_STEPS
        Steps that one run may take: the synchronous limit, or the limit of a job.

    Returns
    -------
    dict[str, Any]
        The measured analysis with its trial and its metadata.
    """
    config = request.model_dump()
    result = _measure_frequency_response(request, config, max_steps=max_steps)
    return _attach_analysis_metadata("frequency_response", config, result)


def validate_parameter_sweep_trial(request: Mapping[str, Any], *axes: str) -> bool:
    """Check a catalogue seed axis before scheduling any of its points.

    Parameters
    ----------
    request : Mapping[str, Any]
        Validated sweep settings, including the operating clock and trial.
    *axes : str
        The bifurcation parameter or the ordered heatmap parameters.

    Returns
    -------
    bool
        Whether the grid supplies a separate catalogue seed at each point.

    Raises
    ------
    ExperimentRejected
        If the axis conflicts with a fixed or fresh trial, or the grid
        cannot be represented as exact integer plot coordinates.

    Notes
    -----
    A called function raises ``ModelInputError`` if the selected model refuses an endpoint or its
    clock.
    """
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
    if seed_axis:
        axis = "sweep" if len(axes) == 1 else ("x" if axes[0] == "seed" else "y")
        start = float(request[f"{axis}_min"])
        stop = float(request[f"{axis}_max"])
        if max(abs(start), abs(stop)) > MAX_PLOT_SEED:
            raise ExperimentRejected(
                field="seed",
                reason="a seed axis must stay within the exact integer range of the plot",
            )
        # A one-cell stream samples only the start. Both bounds must still be valid seeds.
        intervals = max(1, request[f"{axis}_steps"] - 1)
        if not start.is_integer() or not stop.is_integer() or (int(stop) - int(start)) % intervals:
            raise ExperimentRejected(
                field="seed", reason="a seed axis needs integer endpoints and an integer step"
            )
        # Model seed domains are closed integer intervals, also for descending sweeps.
        for value in (start, stop):
            validate_analysis_trial(request, axis_seed=value)
    return seed_axis


def _run_parameter_sweep(
    request: dict[str, Any],
    sweep: Callable[[Callable[..., dict[str, Any]]], dict[str, Any]],
    *,
    seed_axis: bool,
    max_steps: int,
    first_step: bool,
) -> dict[str, Any]:
    """Measure a sweep with one resolved trial or an explicit seed coordinate."""
    model_name = request.get("model_name")
    arguments: dict[str, Any] | None = None
    first_dt = 0.0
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
        nonlocal arguments, first_dt, randomness
        if arguments is None:
            start = dict(point)
            if not model_name:
                start["dt"] = resolve_request_timestep(point.get("dt"))
            spec = _resolve_run(start, model_name, max_steps=max_steps)
            arguments, first_dt = _run_arguments(spec, first_step), spec.dt
            if not seed_axis:
                randomness = spec.to_public_dict()["randomness"]
        params = point["params"]
        if model_name:
            if randomness["seed"] is not None:
                params = {**params, "seed": randomness["seed"]}
            run = simulate_model(**{**arguments, "param_overrides": params})
            if run["effective_inputs"]["step_ms"] < first_dt:
                # A shorter swept time step needs more steps than the first point did.
                _resolve_run(point, model_name, max_steps=max_steps)
            return run
        return simulate(**{**arguments, "params": params})

    result = sweep(simulate_point)
    result["randomness"] = randomness
    return result


def _measure_bifurcation(
    request: BifurcationRequest, config: dict[str, Any], *, max_steps: int, first_step: bool = False
) -> dict[str, Any]:
    """Run every value of the swept parameter."""
    seed_axis = validate_parameter_sweep_trial(config, request.sweep_param)
    sweep = partial(
        bifurcation_sweep,
        base_config=config,
        param_name=request.sweep_param,
        param_min=request.sweep_min,
        param_max=request.sweep_max,
        n_values=request.sweep_steps,
        variable=request.variable,
    )
    return _run_parameter_sweep(
        config, sweep, seed_axis=seed_axis, max_steps=max_steps, first_step=first_step
    )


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
    """
    config = request.model_dump()
    result = _measure_bifurcation(request, config, max_steps=max_steps)
    return _attach_analysis_metadata("bifurcation", config, result)


def _heatmap_grid(request: Mapping[str, Any]) -> dict[str, Any]:
    """Return the two axes of a heatmap request."""
    return {
        name: request[name]
        for name in (
            "param_x",
            "x_min",
            "x_max",
            "x_steps",
            "param_y",
            "y_min",
            "y_max",
            "y_steps",
        )
    }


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
    sweep = partial(heatmap_2d, base_config=request, **_heatmap_grid(request), progress=progress)
    result = _run_parameter_sweep(
        request, sweep, seed_axis=seed_axis, max_steps=max_steps, first_step=False
    )
    return _attach_analysis_metadata("heatmap", request, result)


def require_first_steps(request: SweepRequest, *, max_steps: int = MAX_STEPS) -> None:
    """Compute the first step of the runs of an analysis, and pass on what they refuse.

    A name that a model does not have, a value that its constructor refuses and an equation
    that cannot be computed fail in the first step of a run. Every value of a swept axis is
    tried once; nothing of it is a measurement, so nothing is returned.

    Parameters
    ----------
    request : SweepRequest
        The validated request.
    max_steps : int, default=MAX_STEPS
        Steps that one run may take: the synchronous limit, or the limit of a job.
    """
    config = request.model_dump()
    if isinstance(request, FICurveRequest):
        _measure_fi_curve(request, config, max_steps=max_steps, first_step=True)
    elif isinstance(request, FreqResponseRequest):
        _measure_frequency_response(request, config, max_steps=max_steps, first_step=True)
    elif isinstance(request, BifurcationRequest):
        _measure_bifurcation(request, config, max_steps=max_steps, first_step=True)
    elif isinstance(request, SensitivityRequest):
        _measure_sensitivity(request, config, max_steps=max_steps, first_step=True)
    else:
        _run_parameter_sweep(
            config,
            partial(heatmap_diagonal, base_config=config, **_heatmap_grid(config)),
            seed_axis=validate_parameter_sweep_trial(config, request.param_x, request.param_y),
            max_steps=max_steps,
            first_step=True,
        )
