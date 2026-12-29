# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio catalogue and benchmark routes

"""Expose catalogue, template, DCLS, and benchmark-databank adapters."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, HTTPException, Query, Request

from sc_neurocore.studio.api.analysis_guards import _guard_model_scan_request
from sc_neurocore.studio.api.common import _safe
from sc_neurocore.studio.api.requested_jobs import (
    RequestedJobs,
    add_requested_job_routes,
    requester_of,
)
from sc_neurocore.studio.api.runtime import StudioApiContext
from sc_neurocore.studio.api.schemas import (
    BenchmarkContributeRequest,
    BenchmarkRunRequest,
    DclsEvaluateRequest,
)
from sc_neurocore.studio.benchmark_contribution import (
    ALLOWED_ENVIRONMENT_KEYS,
    FORBIDDEN_KEYS,
    SUBMISSION_SCHEMA_VERSION,
    BenchmarkSubmissionRefused,
    databank_leaderboard,
    run_local_benchmark,
    store_contribution,
)
from sc_neurocore.studio.catalogue_query import (
    CatalogueQuery,
    CatalogueQueryRejected,
    query_catalogue,
)
from sc_neurocore.studio.dcls import (
    dcls_benchmark,
    dcls_forward_parity,
    dcls_kernel_info,
    dcls_tent_profile,
)
from sc_neurocore.studio.model_capabilities import model_capabilities
from sc_neurocore.studio.model_catalogue import ModelDocumentationUnavailable
from sc_neurocore.studio.model_introspection import _fixed_step_attribute, _load_class
from sc_neurocore.studio.model_run_contract import (
    CATALOGUE_CURRENT_DEFAULTS,
    STUDIO_DEFAULT_DT_MS,
)
from sc_neurocore.studio.model_scan import scan_all_models
from sc_neurocore.studio.models import (
    get_model_detail,
    list_models,
    model_documentation,
    model_facets,
)
from sc_neurocore.studio.parameter_range_ends import refused_range_ends
from sc_neurocore.studio.platform.jobs_admission import StudioJobQueueFull
from sc_neurocore.studio.platform.jobs_models import StudioJobRefused, StudioJobRejected
from sc_neurocore.studio.platform.requested_jobs import is_model_scan_job
from sc_neurocore.studio.templates import get_template, list_templates


def _evaluate_dcls(request: DclsEvaluateRequest) -> dict[str, Any]:
    """Return the tent profile and the contraction of the taps that the request gives."""
    given = request.spikes or request.weights_q88
    n_taps = request.n_taps if given is None else len(given)
    spikes = request.spikes or [1] * n_taps
    weights = request.weights_q88 or [256] * n_taps
    if len(spikes) != len(weights):
        raise HTTPException(400, "spikes and weights_q88 must have equal length")
    if "n_taps" in request.model_fields_set and n_taps != request.n_taps:
        raise HTTPException(400, f"n_taps is {request.n_taps}, but the vectors hold {n_taps} taps")
    centre, sigma = request.centre_q88, request.sigma_q88
    profile = dcls_tent_profile(centre, sigma, n_taps)
    forward = dcls_forward_parity(spikes, weights, centre, sigma)
    return {"profile": profile, "forward": forward}


def _model_page(name: str) -> dict[str, Any]:
    """Return the reference page of a model or the HTTP answer that says why there is none."""
    try:
        page = model_documentation(name)
    except ModelDocumentationUnavailable as unavailable:
        raise HTTPException(503, str(unavailable)) from None
    if page is None:
        raise HTTPException(404, f"No documentation for model '{name}'")
    return page


def build_catalogue_router(context: StudioApiContext) -> APIRouter:
    """Build the catalogue and benchmark router over shared Studio runtime state."""
    router = APIRouter()
    analysis_budget = context.analysis_budget
    studio_job_manager = context.studio_job_manager
    settings = context.settings
    databank_path = (
        Path(settings.benchmark_databank_path) if settings.benchmark_databank_path else None
    )

    @router.get("/api/templates")
    def api_templates() -> list[dict[str, Any]]:
        return list_templates()

    @router.get("/api/templates/{name}")
    def api_template(name: str) -> Any:
        t = get_template(name)
        if not t:
            raise HTTPException(404, f"Template '{name}' not found")
        return t

    @router.get("/api/models")
    def api_models() -> Any:
        return _safe(list_models)

    @router.get("/api/models/scan")
    def api_model_scan() -> Any:
        """Run a budgeted synchronous catalogue model scan.

        Full-catalogue scans that exceed the synchronous analysis budget are
        rejected with ``execution_mode=job_required`` so operators use
        :func:`api_model_scan_job` instead of blocking the HTTP request thread.
        """
        duration = 100.0
        _guard_model_scan_request(
            analysis_budget,
            model_count=len(list_models()),
            duration=duration,
        )
        return _safe(lambda: scan_all_models(current=10.0, duration=duration))

    @router.post("/api/models/scan/jobs")
    def api_model_scan_job(request: Request) -> dict[str, Any]:
        """Submit a full-catalogue model scan as an asynchronous Studio job.

        Returns a path-free job record immediately. Poll
        ``GET /api/models/scan/jobs/{job_id}`` for completion; the completed job
        ``result`` carries ``studio.model-scan.v1`` payload with evidence class.
        """
        duration = 100.0
        current = 10.0
        request_id = getattr(request.state, "studio_request_id", None)

        try:
            record = studio_job_manager.submit_process_task(
                kind="model_scan",
                owner=requester_of(request),
                request_id=request_id if isinstance(request_id, str) else None,
                task_path="sc_neurocore.studio.api.model_scan_jobs:execute_model_scan_process_task",
                payload={"current": current, "duration": duration},
            )
        except StudioJobQueueFull:
            raise
        except StudioJobRejected as exc:
            detail = (
                str(exc)
                if isinstance(exc, StudioJobRefused)
                else "Studio job request was rejected."
            )
            raise HTTPException(status_code=422, detail=detail) from None
        public = record.to_public_dict()
        return {
            "execution_mode": "async_job",
            "job": public,
            "job_id": record.job_id,
            "schema_version": "studio.model-scan.job.v1",
            "status_route": f"/api/models/scan/jobs/{record.job_id}",
        }

    add_requested_job_routes(
        router,
        RequestedJobs(
            studio_job_manager, "/api/models/scan/jobs", "model_scan_job", is_model_scan_job
        ),
    )

    @router.get("/api/models/facets")
    def api_model_facets() -> Any:
        return _safe(model_facets)

    @router.get("/api/models/query")
    def api_model_query(request: Request) -> Any:
        """Filter the catalogue on verified readiness, with drill-down facet counts."""
        try:
            query = CatalogueQuery.from_params(dict(request.query_params))
        except CatalogueQueryRejected as exc:
            raise HTTPException(status_code=422, detail={"reason": str(exc)}) from None
        return _safe(lambda: query_catalogue(query))

    @router.get("/api/models/{name}/capabilities")
    def api_model_capabilities(name: str) -> Any:
        """Say which silicon operations this installation can run for one model, and why not."""
        capabilities = _safe(lambda: model_capabilities(name))
        if capabilities is None:
            raise HTTPException(404, f"Model '{name}' is not in the catalogue")
        return capabilities

    @router.get("/api/models/{name}/doc")
    def api_model_doc(name: str) -> Any:
        """Serve one model's reference page, or say why there is none.

        A model without a page and a distribution that packages no pages at all
        are different answers. Reporting the second as the first told an
        operator that this model is undocumented when every model is, for a
        reason that has nothing to do with the model. A descriptor that cannot
        be read answers as it does for the details of the model.
        """
        return _safe(lambda: _model_page(name))

    @router.get("/api/dcls/info")
    def api_dcls_info() -> Any:
        return _safe(dcls_kernel_info)

    @router.get("/api/dcls/benchmark")
    def api_dcls_benchmark() -> Any:
        return _safe(
            lambda: (
                dcls_benchmark()
                or (_ for _ in ()).throw(HTTPException(404, "No recorded DCLS benchmark available"))
            )
        )

    @router.get("/api/benchmarks/schema")
    def api_benchmark_schema() -> Any:
        return {
            "schema_version": SUBMISSION_SCHEMA_VERSION,
            "allowed_environment_keys": sorted(ALLOWED_ENVIRONMENT_KEYS),
            "forbidden_keys": sorted(FORBIDDEN_KEYS),
            "consent": "opt-in; nothing is submitted unless you choose to contribute",
        }

    @router.post("/api/benchmarks/run")
    def api_benchmark_run(run_request: BenchmarkRunRequest) -> Any:
        return _safe(
            lambda: run_local_benchmark(
                n_channels=run_request.n_channels,
                n_taps=run_request.n_taps,
                repeats=run_request.repeats,
            )
        )

    @router.post("/api/benchmarks/contribute")
    def api_benchmark_contribute(contribute_request: BenchmarkContributeRequest) -> Any:
        """Persist an opt-in contribution, preserving only authored domain refusals."""

        def _contribute() -> dict[str, Any]:
            try:
                return store_contribution(
                    contribute_request.submission,
                    contribute_request.handle,
                    path=databank_path,
                    max_bytes=settings.benchmark_max_bytes,
                    max_records=settings.benchmark_max_records,
                )
            except BenchmarkSubmissionRefused as exc:
                raise HTTPException(400, str(exc)) from None

        return _safe(_contribute)

    @router.get("/api/benchmarks/databank")
    def api_benchmark_databank(
        limit: Annotated[int, Query(ge=1, le=1000)] = 100,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> Any:
        """Return a bounded leaderboard page from the capped contribution store."""
        return _safe(
            lambda: databank_leaderboard(
                path=databank_path,
                limit=limit,
                offset=offset,
                max_bytes=settings.benchmark_max_bytes,
                max_records=settings.benchmark_max_records,
            )
        )

    @router.post("/api/dcls/evaluate")
    def api_dcls_evaluate(dcls_request: DclsEvaluateRequest) -> Any:
        return _safe(lambda: _evaluate_dcls(dcls_request))

    @router.get("/api/models/{name}")
    def api_model(name: str) -> Any:
        def detail() -> dict[str, Any]:
            model = get_model_detail(name)
            if model is None:
                raise HTTPException(404, f"Model '{name}' not found")
            if model["parameter_kinds"] is not None and model["timestep_parameter"] is None:
                # A discrete descriptor's iteration interval can differ from the
                # clock accepted by the simulator when the UI submits this detail.
                model["dt"] = _fixed_step_attribute(_load_class(name)) or STUDIO_DEFAULT_DT_MS
            return {
                **model,
                "default_current": CATALOGUE_CURRENT_DEFAULTS.get(name),
                "refused_range_ends": refused_range_ends(name),
            }

        return _safe(detail)

    return router
