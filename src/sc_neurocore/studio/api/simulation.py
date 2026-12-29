# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio simulation and analysis routes

"""Adapt simulation, analysis, characterisation, and E-I network capabilities."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any, Literal, cast

from fastapi import APIRouter, HTTPException, Request

from sc_neurocore.studio.analysis import (
    HeatmapRefused,
    nullclines_2d,
    precision_compare,
)
from sc_neurocore.studio.analysis_manifest import attach_analysis_result_manifest
from sc_neurocore.studio.api.analysis_guards import (
    _attach_analysis_metadata,
    _guard_analysis_request,
    _guard_multi_config_analysis_request,
    _guard_nullcline_grid_request,
    _guard_simulation_request,
    guard_heatmap_budget,
    run_bifurcation_analysis,
    run_fi_curve_analysis,
    run_frequency_response_analysis,
    run_heatmap_analysis,
    run_sensitivity_analysis,
)
from sc_neurocore.studio.api.analysis_jobs import (
    AnalysisJobValidationError,
    submit_analysis_job,
)
from sc_neurocore.studio.api.common import _safe
from sc_neurocore.studio.api.requested_jobs import (
    RequestedJobs,
    add_requested_job_routes,
    requester_of,
)
from sc_neurocore.studio.api.runtime import StudioApiContext
from sc_neurocore.studio.api.schemas import (
    MODEL_RUN_ERROR_RESPONSES,
    PRECISION_ERROR_RESPONSES,
    AnalysisJobRequest,
    BifurcationRequest,
    CompareRequest,
    ExperimentExportRequest,
    FICurveRequest,
    FreqResponseRequest,
    HeatmapRequest,
    ModelSimulateRequest,
    NetworkRequest,
    NullclineRequest,
    PrecisionRequest,
    SensitivityRequest,
    SimulateRequest,
)
from sc_neurocore.studio.bit_true_execution import NativeToolUnavailable
from sc_neurocore.studio.characterize import (
    _catalogue_simulation_count,
    characterize_catalogue,
)
from sc_neurocore.studio.codegen import (
    generate_experiment_script,
    generate_oneliner,
    generate_replay_script,
)
from sc_neurocore.studio.evidence_receipt import attach_evidence_receipt
from sc_neurocore.studio.evidence_scope import simulation_scope
from sc_neurocore.studio.experiment_spec import (
    JOB_MAX_STEPS,
    ExperimentRejected,
    ExperimentSpec,
    require_first_step,
    resolve_experiment,
    run_experiment,
)
from sc_neurocore.studio.firing_pattern import classify_firing_pattern
from sc_neurocore.studio.model_run_contract import ModelInputError
from sc_neurocore.studio.network import simulate_ei_network
from sc_neurocore.studio.platform import AnalysisBudget, AnalysisBudgetError
from sc_neurocore.studio.platform.requested_jobs import is_analysis_job
from sc_neurocore.studio.replay_pack import build_replay_pack, pinned_experiment
from sc_neurocore.studio.simulation_cache import CACHE_RAW_ELEMENT_LIMIT as CACHE_RAW_ELEMENT_LIMIT
from sc_neurocore.studio.simulation_cache import SimulationCache
from sc_neurocore.studio.simulation_manifest import build_simulation_run_manifest
from sc_neurocore.studio.trace_import import TraceImportError, import_voltage_trace

_cache = SimulationCache()


def _resolve_or_422(request: dict[str, Any], *, has_job: bool = True) -> ExperimentSpec:
    """Resolve the effective experiment or raise the structured 422."""
    try:
        return resolve_experiment(request, has_job=has_job)
    except ExperimentRejected as exc:
        raise HTTPException(status_code=422, detail=exc.to_public_detail()) from None


def _resolve_or_422_model(
    request: dict[str, Any],
    *,
    resolve: Callable[[dict[str, Any]], ExperimentSpec] = resolve_experiment,
) -> ExperimentSpec:
    """Resolve a catalogue-model experiment; contract errors become the public 422."""
    try:
        return resolve(request)
    except ExperimentRejected as exc:
        raise HTTPException(status_code=422, detail=exc.to_public_detail()) from None
    except ModelInputError as exc:
        raise HTTPException(status_code=422, detail=exc.to_public_detail()) from None


_resolve_without_job = partial(resolve_experiment, has_job=False)


def _resolve_for_script(request: dict[str, Any]) -> ExperimentSpec:
    """Resolve the experiment of a script, which may be as long as the run of a job.

    A run within the synchronous limit keeps the digest of the simulation route, and a
    longer one gets the digest of its job.
    """
    try:
        return resolve_experiment(request)
    except ExperimentRejected:
        return resolve_experiment(request, max_steps=JOB_MAX_STEPS)


def _request_payload(req: Any) -> dict[str, Any]:
    """Return an export request as the experiment contract's request mapping.

    The ``mode`` discriminator selects the schema; it is not part of the
    experiment, so it never reaches the contract or a digest.
    """
    payload = dict(req.model_dump())
    payload.pop("mode", None)
    return payload


def _cached_replay(spec: ExperimentSpec) -> dict[str, Any] | None:
    """Return the cached result of a replayable experiment, marked as a cache hit.

    The replay carries its own receipt rather than the fresh run's: the two
    responses differ in their ``cache`` block, so a receipt copied across would
    no longer seal what it accompanies. Both name the same run through
    ``scope.experiment_sha256``.
    """
    if not spec.cacheable:
        return None
    cached = _cache.get(spec.experiment_sha256)
    if cached is None:
        return None
    replay = dict(cached)
    replay["cache"] = {"hit": True, "key": spec.experiment_sha256}
    return _sealed_simulation(replay)


def _run_and_record(
    spec: ExperimentSpec, *, source: Literal["ode", "model"], request_payload: dict[str, Any]
) -> dict[str, Any]:
    """Execute a resolved experiment, attach pattern and manifest, store a replay."""
    result = run_experiment(spec)
    result["pattern"] = classify_firing_pattern(result["spikes"], result["n_steps"], result["dt"])
    result["cache"] = {"hit": False, "key": spec.experiment_sha256}
    result["run_metadata"] = build_simulation_run_manifest(
        source=source,
        request_payload=request_payload,
        result_payload=result,
    ).to_public_dict()
    if spec.cacheable:
        _cache.put(spec.experiment_sha256, result)
    return _sealed_simulation(result)


def _sealed_simulation(result: dict[str, Any]) -> dict[str, Any]:
    """Attach the produced-evidence receipt for one simulation response."""
    return attach_evidence_receipt(
        result,
        lane="simulation",
        status="completed",
        binding="produced",
        scope=simulation_scope(result),
    )


def run_catalogue_simulation(
    request: ModelSimulateRequest, analysis_budget: AnalysisBudget, *, has_job: bool = True
) -> dict[str, Any]:
    """Resolve and run the same catalogue experiment for JSON and SVG consumers.

    A replay can reuse the sealed result. A fresh run uses the synchronous
    admission budget and the simulator's structured HTTP refusal contract.
    A run above a limit is referred to a job unless the caller needs an answer
    that no job gives.
    """
    payload = request.model_dump()
    spec = _resolve_or_422_model(payload, resolve=partial(resolve_experiment, has_job=has_job))
    cached = _cached_replay(spec)
    if cached is not None:
        return cached
    _guard_simulation_request(analysis_budget, request, has_job=has_job)
    return cast(
        "dict[str, Any]",
        _safe(lambda: _run_and_record(spec, source="model", request_payload=payload)),
    )


def build_simulation_router(context: StudioApiContext) -> APIRouter:
    """Build the simulation and analysis router over shared Studio runtime state."""
    router = APIRouter()
    analysis_budget = context.analysis_budget
    studio_job_manager = context.studio_job_manager

    @router.post("/api/analysis/jobs")
    def api_analysis_job(req: AnalysisJobRequest, request: Request) -> dict[str, Any]:
        """Submit a heavy analysis run as an asynchronous Studio job.

        Use this when a synchronous analysis route returns
        ``execution_mode=job_required``. The job result carries the same
        analysis payload shape as the corresponding synchronous endpoint.
        """
        try:
            request_id = getattr(request.state, "studio_request_id", None)
            return submit_analysis_job(
                studio_job_manager,
                req,
                owner=requester_of(request),
                request_id=request_id if isinstance(request_id, str) else None,
            )
        except (AnalysisBudgetError, AnalysisJobValidationError, ExperimentRejected) as exc:
            raise HTTPException(status_code=422, detail=exc.to_public_detail()) from None

    add_requested_job_routes(
        router,
        RequestedJobs(studio_job_manager, "/api/analysis/jobs", "analysis_job", is_analysis_job),
    )

    @router.post("/api/simulate", responses=MODEL_RUN_ERROR_RESPONSES)
    def api_simulate(req: SimulateRequest) -> Any:
        """Simulate the equation playground under the effective experiment contract.

        The request resolves into one ``experiment`` (equation digest,
        numerical profile, exact step count, typed initial state, protocol
        with drive digest, randomness contract, backend and runtime digests)
        before anything runs; the result cache is keyed by that digest and a
        fresh stochastic trial is never cached. Requests over the synchronous
        limit can be referred to a job. A step count beyond Studio's numeric
        range is refused in both execution modes.
        """
        spec = _resolve_or_422(req.model_dump())
        cached = _cached_replay(spec)
        if cached is not None:
            return cached
        _guard_analysis_request(
            analysis_budget, simulation_count=1, duration=spec.duration_ms, dt=spec.dt
        )
        return _safe(lambda: _run_and_record(spec, source="ode", request_payload=req.model_dump()))

    @router.post("/api/models/simulate", responses=MODEL_RUN_ERROR_RESPONSES)
    def api_model_simulate(req: ModelSimulateRequest) -> Any:
        """Simulate one catalogue model under the fail-closed run contract.

        The request resolves into one ``experiment`` (model revision and
        descriptor/schema digests, numerical profile, effective dt and exact
        step count, typed initial state, protocol with drive digest,
        randomness contract, backend selection, runtime digest) before
        anything runs; the cache is keyed by that digest. A rejected request
        (HTTP 422 ``invalid_model_input`` or ``experiment_rejected``) or a
        numerical failure (HTTP 422 ``model_simulation_failed``) is never
        cached and never returns a success payload; a successful run carries
        its ``effective_inputs`` receipt, the declared ``state_layout`` with
        its custody verdict, exact initial and final snapshots, the
        full-resolution ``raw`` block and the ``display`` projection. The run
        executes on the Python custody backend so every declared variable is
        observed.
        """
        return run_catalogue_simulation(req, analysis_budget)

    @router.get("/api/cache/stats")
    def api_cache_stats() -> dict[str, int]:
        return _cache.statistics()

    @router.post("/api/compare")
    def api_compare(req: CompareRequest) -> Any:
        """Compare two runs with their resolved inputs and recorded trial seeds."""

        def fn() -> dict[str, Any]:
            requests = [
                (SimulateRequest if "equations" in config else ModelSimulateRequest).model_validate(
                    {
                        "duration": 200.0,
                        **({"current": 10.0} if "equations" in config else {}),
                        **config,
                    }
                )
                for config in (req.config_a, req.config_b)
            ]
            _guard_multi_config_analysis_request(analysis_budget, requests)
            left, right = (
                _resolve_or_422_model(config.model_dump(), resolve=_resolve_without_job)
                for config in requests
            )
            payload = {"a": run_experiment(left), "b": run_experiment(right)}
            return attach_analysis_result_manifest(
                analysis_type="compare",
                source="mixed",
                request_payload=req.model_dump(),
                result_payload=payload,
            )

        return _safe(fn)

    @router.post("/api/fi-curve", responses=MODEL_RUN_ERROR_RESPONSES)
    def api_fi_curve(req: FICurveRequest) -> Any:
        _guard_analysis_request(
            analysis_budget,
            simulation_count=req.i_steps,
            duration=req.duration,
            dt=req.dt,
        )

        def fn() -> dict[str, Any]:
            try:
                return run_fi_curve_analysis(req)
            except ExperimentRejected as exc:
                raise HTTPException(status_code=422, detail=exc.to_public_detail()) from None

        return _safe(fn)

    @router.post("/api/bifurcation", responses=MODEL_RUN_ERROR_RESPONSES)
    def api_bifurcation(req: BifurcationRequest) -> Any:
        _guard_analysis_request(
            analysis_budget,
            simulation_count=req.sweep_steps,
            duration=req.duration,
            dt=req.dt,
            model_name=req.model_name,
        )

        def fn() -> dict[str, Any]:
            try:
                return run_bifurcation_analysis(req)
            except ExperimentRejected as refusal:
                raise HTTPException(status_code=422, detail=refusal.to_public_detail()) from None

        return _safe(fn)

    @router.post("/api/sensitivity", responses=MODEL_RUN_ERROR_RESPONSES)
    def api_sensitivity(req: SensitivityRequest) -> Any:
        _guard_analysis_request(
            analysis_budget,
            simulation_count=1 + 2 * len(req.perturbation_parameters()),
            duration=req.duration,
            dt=req.dt,
            model_name=req.model_name,
        )

        def fn() -> dict[str, Any]:
            try:
                return run_sensitivity_analysis(req)
            except ExperimentRejected as refusal:
                raise HTTPException(status_code=422, detail=refusal.to_public_detail()) from None

        return _safe(fn)

    @router.post("/api/nullclines")
    def api_nullclines(req: NullclineRequest) -> Any:
        _guard_nullcline_grid_request(
            analysis_budget,
            grid_size=req.grid_size,
            equation_count=len(req.equations),
        )

        def fn() -> dict[str, Any]:
            ranges = {k: (v[0], v[1]) for k, v in req.ranges.items() if len(v) == 2}
            payload = nullclines_2d(
                req.equations,
                req.params,
                req.var_names,
                ranges,
                req.grid_size,
                current=req.current,
                held=req.held,
            )
            return _attach_analysis_metadata("nullclines", req.model_dump(), payload)

        return _safe(fn)

    @router.post("/api/precision", responses=PRECISION_ERROR_RESPONSES)
    def api_precision(req: PrecisionRequest) -> Any:
        # Three runs: float64 reference, bit-true kernel, parameter-quantised float64.
        _guard_analysis_request(
            analysis_budget,
            simulation_count=3,
            duration=req.duration,
            dt=req.dt,
            has_job=False,
        )

        def fn() -> dict[str, Any]:
            try:
                payload = precision_compare(
                    equations=req.equations,
                    threshold=req.threshold,
                    reset=req.reset,
                    params=req.params,
                    init=req.init,
                    dt=req.dt,
                    duration=req.duration,
                    current=req.current,
                    protocol=req.protocol,
                    frequency_hz=req.frequency_hz,
                    q_format=req.q_format,
                    overflow=req.overflow,
                    rounding=req.rounding,
                    detection=req.detection,
                )
            except NativeToolUnavailable as exc:
                raise HTTPException(status_code=503, detail=exc.to_public_detail()) from None
            return _attach_analysis_metadata("precision", req.model_dump(), payload)

        return _safe(fn)

    @router.post("/api/freq-response", responses=MODEL_RUN_ERROR_RESPONSES)
    def api_freq_response(req: FreqResponseRequest) -> Any:
        _guard_analysis_request(
            analysis_budget,
            simulation_count=req.n_freqs,
            duration=req.duration,
            dt=req.dt,
            model_name=req.model_name,
        )

        def fn() -> dict[str, Any]:
            try:
                return run_frequency_response_analysis(req)
            except ExperimentRejected as refusal:
                raise HTTPException(status_code=422, detail=refusal.to_public_detail()) from None

        return _safe(fn)

    @router.post("/api/heatmap")
    def api_heatmap(req: HeatmapRequest) -> Any:
        """Measure a y-row, x-column firing-rate map or refuse the incomplete sweep."""
        payload = req.model_dump()
        guard_heatmap_budget(analysis_budget, payload)

        def fn() -> dict[str, Any]:
            try:
                return run_heatmap_analysis(payload)
            except (HeatmapRefused, ExperimentRejected) as refusal:
                raise HTTPException(status_code=422, detail=refusal.to_public_detail()) from None

        return _safe(fn)

    @router.post("/api/codegen", responses=MODEL_RUN_ERROR_RESPONSES)
    def api_codegen(req: ExperimentExportRequest) -> Any:
        """Export Python that runs this exact experiment somewhere else.

        The request is resolved through the effective experiment contract
        before any code is written, so the script inherits the run's timestep,
        drive protocol, initial state, parameter overrides and randomness
        instead of restating a guess about the model's constructor. A drawn
        stochastic seed is pinned, so the exported script replays the trial it
        was exported from; the digest is the one of that pinned request. The
        script refuses to report a result if the
        installed package resolves a different experiment. A request the
        contract rejects is refused here too (HTTP 422), never exported as
        code that would fail or, worse, quietly run something else. Equations
        whose first step cannot be computed and models that cannot be built are
        refused with the run's reason. Nothing but that step is computed here,
        so a run may be as long as the run of a job.
        """
        payload = _request_payload(req)
        asked = _resolve_or_422_model(payload, resolve=_resolve_for_script)
        sealed, spec = pinned_experiment(payload, asked)
        _safe(lambda: require_first_step(spec))
        return {
            "script": generate_experiment_script(spec, sealed),
            "oneliner": generate_oneliner(spec, sealed),
            "replay_script": generate_replay_script(),
            "experiment_sha256": spec.experiment_sha256,
            "request": sealed,
        }

    @router.post("/api/export/replay-pack", responses=MODEL_RUN_ERROR_RESPONSES)
    def api_export_replay_pack(req: ExperimentExportRequest) -> Any:
        """Export a sealed pack another installation can run and compare.

        The experiment is resolved, its randomness pinned and the run executed
        once; the pack carries the re-resolvable request, the specification,
        the scientific identity digest, the complete expectation (every spike
        event, full scalar/vector samples bound to trace digests, initial/final
        state and drive digest) and the environment that sealed it. Missing raw
        evidence or excessive pack size returns a structured HTTP 422 refusal. Replay it with
        ``python -m sc_neurocore.studio.replay_pack <pack.json>``.
        """
        payload = _request_payload(req)
        _resolve_or_422_model(payload, resolve=_resolve_without_job)
        _guard_simulation_request(analysis_budget, req, has_job=False)
        return _safe(lambda: build_replay_pack(payload))

    @router.post("/api/export/replay-notebook", responses=MODEL_RUN_ERROR_RESPONSES)
    def api_export_replay_notebook(req: ExperimentExportRequest) -> Any:
        """Export a cited Jupyter notebook that carries and replays a sealed pack.

        The pack is built exactly as ``/api/export/replay-pack`` builds it and
        embedded in the notebook, so the notebook runs on another installation
        without any file from this one.
        """
        from sc_neurocore.studio.replay_notebook import notebook_from_pack

        payload = _request_payload(req)
        _resolve_or_422_model(payload, resolve=_resolve_without_job)
        _guard_simulation_request(analysis_budget, req, has_job=False)
        return _safe(lambda: notebook_from_pack(build_replay_pack(payload)))

    @router.post("/api/classify", responses=MODEL_RUN_ERROR_RESPONSES)
    def api_classify(req: SimulateRequest) -> Any:
        """Classify the firing pattern of the requested equation experiment.

        The response carries the raw run and its resolved experiment. A fresh
        stochastic run records its seed so the classification can be replayed.
        """
        _guard_analysis_request(
            analysis_budget,
            simulation_count=1,
            duration=req.duration,
            dt=req.dt,
            has_job=False,
        )
        spec = _resolve_or_422(req.model_dump(), has_job=False)

        def fn() -> dict[str, Any]:
            result = run_experiment(spec)
            result["pattern"] = classify_firing_pattern(
                result["spikes"], result["n_steps"], result["dt"]
            )
            return result

        return _safe(fn)

    @router.post("/api/characterize")
    def api_characterize(req: ModelSimulateRequest) -> Any:
        """Return measured characterisation samples with their validity and threshold bounds."""
        _guard_analysis_request(
            analysis_budget,
            simulation_count=_catalogue_simulation_count(req.params),
            duration=req.duration,
            dt=req.dt,
            model_name=req.name,
            params=req.params,
            has_job=False,
        )

        def fn() -> dict[str, Any]:
            try:
                return characterize_catalogue(req.model_dump())
            except ExperimentRejected as exc:
                raise HTTPException(status_code=422, detail=exc.to_public_detail()) from None

        return _safe(fn)

    @router.post("/api/multi-simulate")
    def api_multi_simulate(configs: list[ModelSimulateRequest]) -> Any:
        if configs:
            _guard_multi_config_analysis_request(analysis_budget, configs[:4])

        specs = [
            _resolve_or_422_model(cfg.model_dump(), resolve=_resolve_without_job)
            for cfg in configs[:4]
        ]

        def fn() -> list[dict[str, Any]]:
            results: list[dict[str, Any]] = []
            for cfg, spec in zip(configs[:4], specs, strict=True):
                cached = _cached_replay(spec)
                results.append(
                    cached
                    if cached is not None
                    else _run_and_record(spec, source="model", request_payload=cfg.model_dump())
                )
            return results

        return _safe(fn)

    @router.post("/api/import-trace")
    def api_import_trace(data: dict[str, Any]) -> Any:
        """Import finite voltage samples with an optional explicit time axis."""
        try:
            return import_voltage_trace(data)
        except TraceImportError as exc:
            raise HTTPException(422, str(exc)) from exc

    @router.post("/api/network/ei")
    def api_network_ei(req: NetworkRequest) -> Any:
        return _safe(
            lambda: simulate_ei_network(
                n_exc=req.n_exc,
                n_inh=req.n_inh,
                w_ee=req.w_ee,
                w_ei=req.w_ei,
                w_ie=req.w_ie,
                w_ii=req.w_ii,
                p_conn=req.p_conn,
                ext_rate=req.ext_rate,
                duration=req.duration,
                dt=req.dt,
            )
        )

    return router
